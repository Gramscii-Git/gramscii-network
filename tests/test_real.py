"""Against the real llama-server and a real GGUF file: what the stand-in cannot show, as it has no context, no memory
and no timings. Run before a release, on any small chat model:

    GRAMSCII_REAL_GGUF=/path/to/Qwen3.5-0.8B-Q8_0.gguf uv run pytest -q -m real

Without GRAMSCII_REAL_GGUF, or without llama-server on the PATH, these tests are skipped."""

import asyncio
import datetime
import hashlib
import os
import shutil
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import psutil
import pytest
from aiohttp import ClientSession, ClientTimeout
from conftest import Node, created, paired

from gramscii_network import backend, catalogue, serving
from gramscii_network.backend import Failed, Files, Servers
from gramscii_network.discovery import Seen

GGUF = os.environ.get("GRAMSCII_REAL_GGUF")
BINARY = shutil.which("llama-server")
pytestmark = [
    pytest.mark.real,
    pytest.mark.skipif(not GGUF or not BINARY, reason="needs GRAMSCII_REAL_GGUF and llama-server on the PATH"),
]
WORDS = " ".join(f"word{i}" for i in range(330))  # about 1,200 tokens of prompt


def model(slots: int = 2, context: int = 2048) -> catalogue.Model:
    moment = datetime.datetime.now(datetime.UTC).strftime(catalogue.MOMENT)
    url = f"{catalogue.HUB}/real/chat-GGUF/resolve/{'0' * 40}/chat.gguf"
    return catalogue.Model("chat", url, "a" * 64, Path(GGUF).stat().st_size, context, 0, ("-np", str(slots)), moment)


def placed(files: Files, chat: catalogue.Model) -> None:
    """The real file, linked where this device keeps it and marked checked: no download, no hashing of gigabytes."""
    files.path(chat.weights).symlink_to(Path(GGUF).resolve())
    files.marker(chat.weights).write_text(chat.weights.sha256)


async def chat(session: ClientSession, base: str, words: str = WORDS, tokens: int = 24, **fields) -> tuple:
    body = {"model": "chat", "max_tokens": tokens, "messages": [{"role": "user", "content": words}], **fields}
    async with session.post(f"{base}/v1/chat/completions", json=body) as response:
        return response.status, await response.text()


async def test_every_slot_has_the_whole_context_so_requests_at_once_all_get_answered(tmp_path):
    files, chat_model = Files(tmp_path / "models"), model(slots=2)
    placed(files, chat_model)
    pool = Servers(files, 16 * catalogue.GIB, BINARY, tmp_path / "logs")
    try:
        base = await pool.acquire(chat_model)
        async with ClientSession(timeout=ClientTimeout(total=300)) as session:
            answers = await asyncio.gather(*(chat(session, base) for _ in range(2)))
        assert [status for status, _ in answers] == [200, 200], [text[:200] for _, text in answers]
        pool.release(chat_model, base)
    finally:
        await pool.close()


async def test_a_model_larger_than_the_budget_is_never_started(tmp_path):
    files, chat_model = Files(tmp_path / "models"), model()
    placed(files, chat_model)
    pool = Servers(files, chat_model.memory - 1, BINARY, tmp_path / "logs")
    try:
        with pytest.raises(Failed):
            await pool.acquire(chat_model)
        assert pool.running == {}
    finally:
        await pool.close()


async def test_a_real_llama_server_left_by_an_agent_that_died_is_stopped(tmp_path):
    files, chat_model = Files(tmp_path / "models"), model()
    placed(files, chat_model)
    from conftest import free_port

    command = f"{BINARY} -m {files.path(chat_model.weights)} --port {free_port()} -c 512 > /dev/null 2>&1 &"
    subprocess.run(["sh", "-c", command], check=True)  # its parent, the shell, is gone at once
    deadline = time.monotonic() + 10
    while not (found := backend.orphans(files.root)) and time.monotonic() < deadline:
        await asyncio.sleep(0.1)
    assert len(found) == 1
    pool = Servers(files, 16 * catalogue.GIB, BINARY, tmp_path / "logs")
    try:
        found[0].wait(timeout=10)
        assert not psutil.pid_exists(found[0].pid) or found[0].status() == psutil.STATUS_ZOMBIE
    finally:
        await pool.close()


async def test_answers_measure_the_device_and_a_cut_answer_reaches_the_app_as_an_error(tmp_path):
    me = created(tmp_path / "a", "home")
    chat_model = model(slots=1, context=4096)
    catalogue.save(me.root, catalogue.Catalogue(()).put(chat_model))
    node = Node(me, "Mac A", real=BINARY)
    placed(node.files, chat_model)
    await node.start()
    try:
        base = f"http://127.0.0.1:{node.gateway.port}"
        async with ClientSession(timeout=ClientTimeout(total=300)) as session:
            status, _ = await chat(session, base, "Count from one to forty.", tokens=64)
            assert status == 200
            assert node.agent.speed.rates()["chat"] > 0  # llama-server's own timings, read as the answer passed
            assert node.agent.state()["speed"] > 0
            asking = asyncio.ensure_future(
                chat(session, base, "Write a long story about a lighthouse.", tokens=800, stream=True)
            )
            await asyncio.sleep(3)
            for server in node.servers.running.values():
                server.process.kill()  # the llama-server answering dies midway
            status, streamed = await asking
        assert status == 200 and streamed.endswith(serving.CUT.decode()) and "[DONE]" not in streamed
    finally:
        await node.close()


async def test_two_agents_agree_on_the_seed_route_a_chat_and_transfer_the_real_file(tmp_path):
    owner = created(tmp_path / "owner", "home")
    peer = paired(tmp_path / "peer", owner, None)
    with Path(GGUF).open("rb") as source:
        chat_model = replace(model(slots=1), sha256=hashlib.file_digest(source, "sha256").hexdigest())
    for me in (owner, peer):
        catalogue.save(me.root, catalogue.Catalogue(()).put(chat_model))
    first = await Node(owner, "Owner", real=BINARY).start()
    try:
        placed(first.files, chat_model)
        second = await Node(peer, "Peer", real=BINARY).start()
        try:
            for node, other in ((first, second), (second, first)):
                node.agent.seen(other.me.device, Seen(other.me.device, ("127.0.0.1",), other.port))
                await node.agent._mesh_round()
            assert first.agent.plan == second.agent.plan
            assert second.agent.plan.seeds == {"chat": owner.device}
            status, device, body = await second.ask(
                "chat", messages=[{"role": "user", "content": "Hello"}], max_tokens=8
            )
            assert status == 200 and device == "Owner" and body["choices"]
            await second.agent.keeper.download(chat_model)
            assert second.files.complete(chat_model) and second.agent.state()["stalled"] == []
        finally:
            await second.close()
    finally:
        await first.close()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-m", "real"]))
