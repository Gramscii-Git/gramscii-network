"""The llama-server processes of one device, with the stand-in for llama-server."""

import asyncio
import datetime

import psutil
import pytest
from conftest import STAND_IN

from gramscii_network import backend, catalogue, hardware
from gramscii_network.backend import Busy, Failed, Files, Full, Running, Servers, probe
from gramscii_network.catalogue import MIB


def model(name: str, flags: tuple[str, ...] = (), draft: catalogue.Weights | None = None) -> catalogue.Model:
    moment = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    url = f"{catalogue.HUB}/example/{name}-GGUF/resolve/{'0' * 40}/{name}-Q4_K_M.gguf"
    return catalogue.Model(name, url, "0" * 64, 100 * MIB, 2048, 0, flags, moment, draft=draft)


def servers(tmp_path, budget: int) -> Servers:
    binary = tmp_path / "llama-server"
    binary.write_text(STAND_IN)
    binary.chmod(0o755)
    return Servers(Files(tmp_path / "models"), budget, str(binary), tmp_path / "logs")


async def test_two_models_asked_at_once_never_load_beyond_the_memory_budget(tmp_path):
    chat, embeddings = model("chat"), model("embeddings")
    pool = servers(tmp_path, chat.memory + embeddings.memory // 2)  # room for one of them only
    try:
        answers = await asyncio.gather(pool.acquire(chat), pool.acquire(embeddings), return_exceptions=True)
        assert sorted(type(answer).__name__ for answer in answers) == ["Busy", "str"]
        assert sum(server.model.memory for server in pool.running.values()) <= pool.budget
        assert all(server.process.returncode is None for server in pool.running.values())
    finally:
        await pool.close()


async def test_a_model_frees_its_memory_for_another_once_its_request_ends(tmp_path):
    chat, embeddings = model("chat"), model("embeddings")
    pool = servers(tmp_path, chat.memory + embeddings.memory // 2)
    try:
        url = await pool.acquire(chat)
        try:
            await pool.acquire(embeddings)
            raise AssertionError("embeddings loaded while chat was serving a request")
        except Busy:
            pass
        pool.release(chat, url)
        await pool.acquire(embeddings)
        assert list(pool.running) == ["embeddings"]
    finally:
        await pool.close()


async def test_accelerator_memory_the_owner_s_programs_take_is_left_to_them(tmp_path):
    chat = model("chat")
    pool = servers(tmp_path, chat.memory * 2)
    try:
        pool.owner_memory = chat.memory * 3 // 2  # a render holds most of the graphics card
        try:
            await pool.acquire(chat)
            raise AssertionError("chat loaded into the memory the owner's render takes")
        except Busy:
            pass
        pool.owner_memory = 0
        await pool.acquire(chat)
    finally:
        await pool.close()


def test_a_llama_server_that_stopped_before_it_was_measured_takes_no_processor_time(tmp_path):
    held = servers(tmp_path, 1024 * MIB)
    held.running["tiny"] = Running(model("tiny"), None, "http://127.0.0.1:1", meter=None)
    assert held.cpu() == 0.0


async def test_a_request_that_ends_after_its_llama_server_died_leaves_the_new_one_busy(tmp_path):
    chat = model("chat")
    pool = servers(tmp_path, chat.memory * 2)
    try:
        crashed = await pool.acquire(chat)
        pool.running["chat"].process.kill()
        await pool.running["chat"].process.wait()  # it dies while it answers the first request
        await pool.acquire(chat)  # a second request starts a new one
        pool.release(chat, crashed)  # the first request ends, with an error
        assert pool.running["chat"].active == 1  # the new one still serves the second
    finally:
        await pool.close()


async def test_a_llama_server_takes_as_many_requests_as_it_has_slots_and_more_only_from_those_that_may_wait(tmp_path):
    chat = model("chat", ("-np", "2"))
    pool = servers(tmp_path, chat.memory * 2)
    try:
        for _ in range(2):
            await pool.acquire(chat, queue=False)
        with pytest.raises(Full):
            await pool.acquire(chat, queue=False)
        await pool.acquire(chat)  # a request that may wait takes its place in llama-server's queue
        assert pool.running["chat"].slots == 2 and pool.running["chat"].active == 3
    finally:
        await pool.close()


async def test_llama_server_keeps_no_prompts_beside_its_slots_where_it_knows_how(tmp_path):
    chat, embeddings = model("chat"), model("embeddings")
    pool = servers(tmp_path, chat.memory + embeddings.memory)
    try:
        await pool.acquire(chat)
        pool.options -= {"--cache-ram", "-cram"}  # an older llama-server, which keeps none
        await pool.acquire(embeddings)
        arguments = {name: psutil.Process(server.process.pid).cmdline() for name, server in pool.running.items()}
        assert arguments["chat"][arguments["chat"].index("--cache-ram") + 1] == "0"
        assert "--cache-ram" not in arguments["embeddings"]
    finally:
        await pool.close()


def test_the_version_and_options_of_llama_server_are_read_and_a_program_that_is_not_one_is_refused(tmp_path):
    pool = servers(tmp_path, 1024 * MIB)
    assert pool.version == "0 (stand-in)"
    assert {"--cache-ram", "-cram", "-np", "--parallel", "--spec-type"} <= pool.options
    assert not {"--draft-max", "--spec-ngram-mod-n-max", "--spec-draft-n-max"} & pool.options  # removed, or only named
    other = tmp_path / "other"  # a program whose help this program does not read as llama-server's
    other.write_text("#!/bin/sh\necho 'version: 2 (other)'\necho '--help   print usage'\n")
    other.chmod(0o755)
    with pytest.raises(OSError, match="does not list --alias, --host, --port, -c, -m, -ngl"):
        probe(str(other))
    for program in ("/usr/bin/true", str(tmp_path / "missing")):
        with pytest.raises(OSError):
            probe(program)


async def test_a_model_whose_options_the_llama_server_does_not_know_is_not_started(tmp_path):
    known, unknown = model("known", ("--spec-type", "ngram-mod")), model("unknown", ("--spec-ngram-mod-n-max", "64"))
    kind = model("kind", ("--spec-type", "ngram-map-k4v"))  # an option it knows, with a kind it does not list
    for listed in ("--spec-type none,draft-mtp,ngram-mod   types", "--spec-type [none|draft-mtp|ngram-mod]   types"):
        assert {"--spec-type draft-mtp", "--spec-type ngram-mod"} <= backend._options(listed)
    pool = servers(tmp_path, known.memory + unknown.memory)
    try:
        assert pool.runs(known) and not pool.runs(unknown) and not pool.runs(kind)
        with pytest.raises(Failed, match="does not know --spec-ngram-mod-n-max, which unknown needs"):
            await pool.acquire(unknown)
        assert pool.running == {}
        await pool.acquire(known)
        assert list(pool.running) == ["known"]
    finally:
        await pool.close()


async def test_llama_server_drafts_with_the_draft_model_s_file_on_this_device(tmp_path):
    url = f"{catalogue.HUB}/example/draft-GGUF/resolve/{'0' * 40}/draft-Q8_0.gguf"
    draft = catalogue.Weights(url, "1" * 64, 10 * MIB, 0)
    drafted = model("drafted", ("--spec-type", "draft-simple"), draft)
    pool = servers(tmp_path, drafted.memory)
    try:
        pool.files.path(drafted.weights).write_bytes(b"0" * drafted.bytes)
        pool.files.marker(drafted.weights).write_text(drafted.sha256)
        assert pool.files.ready(drafted.weights) and not pool.files.complete(drafted)  # its draft model is missing
        assert pool.files.held((drafted,)) == drafted.bytes
        pool.files.partial(draft).write_bytes(b"half")
        assert pool.files.held((drafted,)) == drafted.bytes + 4  # the part of the draft model downloaded
        assert pool.runs(drafted)
        await pool.acquire(drafted)
        arguments = psutil.Process(pool.running["drafted"].process.pid).cmdline()
        assert arguments[arguments.index("--spec-draft-model") + 1] == str(pool.files.path(draft))
        assert arguments[arguments.index("--spec-type") + 1] == "draft-simple"
        pool.options -= {"--spec-draft-model"}  # a llama-server that does not know it
        assert not pool.runs(drafted)
    finally:
        await pool.close()


def _arguments(pool: Servers, name: str) -> list[str]:
    return psutil.Process(pool.running[name].process.pid).cmdline()


async def test_every_slot_has_the_whole_context_of_its_entry_in_a_cache_of_its_own(tmp_path):
    alone, shared = model("alone"), model("shared", ("-np", "3", "-fa", "on"))
    assert (alone.slots, shared.slots) == (1, 3) and shared.launch == ("-fa", "on")
    assert shared.memory - alone.memory == 2 * 2048 * 0  # no cache per token in these files: the context weighs nothing
    pool = servers(tmp_path, alone.memory + shared.memory)
    try:
        await pool.acquire(alone)
        await pool.acquire(shared)
        for name, slots in (("alone", 1), ("shared", 3)):
            arguments = _arguments(pool, name)
            assert arguments[arguments.index("-c") + 1] == str(2048 * slots)
            assert arguments.count("-np") == 1 and arguments[arguments.index("-np") + 1] == str(slots)
            assert "--no-kv-unified" in arguments
        assert pool.running["shared"].slots == 3
    finally:
        await pool.close()


async def test_a_model_larger_than_the_memory_this_device_gives_models_is_never_started(tmp_path):
    chat = model("chat")
    pool = servers(tmp_path, chat.memory - 1)
    try:
        with pytest.raises(Failed, match="more than the"):
            await pool.acquire(chat)
        assert pool.running == {}
    finally:
        await pool.close()


async def test_a_model_that_could_not_load_is_not_started_again_for_a_while(tmp_path):
    chat = model("chat")
    pool = servers(tmp_path, chat.memory * 2)
    try:
        good = pool.binary
        pool.binary = "/usr/bin/false"
        with pytest.raises(Failed, match="stopped while loading"):
            await pool.acquire(chat)
        pool.binary = good
        with pytest.raises(Failed, match=f"less than {backend.AGAIN} seconds ago"):
            await pool.acquire(chat)  # not started anew for each request
        pool.failed["chat"] = 0  # the pause is over
        assert await pool.acquire(chat)
    finally:
        await pool.close()


async def test_a_model_waits_for_the_memory_the_owner_s_programs_take_and_idle_models_make_room(tmp_path, monkeypatch):
    chat, embeddings = model("chat"), model("embeddings")
    pool = servers(tmp_path, chat.memory * 4)
    try:
        url = await pool.acquire(chat)
        monkeypatch.setattr(hardware, "available", lambda: embeddings.memory - 1)  # the owner's programs take the rest
        with pytest.raises(Busy):
            await pool.acquire(embeddings)
        pool.release(chat, url)
        freed = {"now": embeddings.memory - 1}

        def available() -> int:
            return freed["now"] + (0 if "chat" in pool.running else chat.memory)

        monkeypatch.setattr(hardware, "available", available)
        await pool.acquire(embeddings)  # the idle chat model made room
        assert list(pool.running) == ["embeddings"]
        pool.shared = False  # a graphics card of its own: the owner's programs use other memory
        monkeypatch.setattr(hardware, "available", lambda: 0)
        await pool.acquire(chat)
    finally:
        await pool.close()


async def test_each_start_of_a_model_writes_a_log_of_its_own_and_keeps_the_one_before(tmp_path):
    chat = model("chat")
    pool = servers(tmp_path, chat.memory * 2)
    try:
        await pool.acquire(chat)
        await pool._stop(pool.running["chat"])
        (tmp_path / "logs" / "chat.log").write_text("the first start")
        await pool.acquire(chat)
        assert (tmp_path / "logs" / "chat.log.1").read_text() == "the first start"
        assert "the first start" not in (tmp_path / "logs" / "chat.log").read_text()
    finally:
        await pool.close()


async def test_a_llama_server_being_stopped_still_counts_its_memory(tmp_path):
    chat, embeddings = model("chat"), model("embeddings")
    pool = servers(tmp_path, chat.memory + embeddings.memory // 2)
    try:
        await pool.acquire(chat)
        stopping = pool.running["chat"]
        pool.release(chat, stopping.url)
        pool.stopping.append(stopping)  # stopped by the reaper, its process not yet gone
        del pool.running["chat"]
        with pytest.raises(Busy):
            await pool.acquire(embeddings)
        pool.stopping.remove(stopping)
        await pool._stop(stopping)
        await pool.acquire(embeddings)
    finally:
        await pool.close()


def test_a_llama_server_left_by_an_agent_that_died_is_stopped_when_the_next_one_starts(tmp_path):
    import subprocess
    import sys
    import time

    (tmp_path / "models").mkdir()
    file = (tmp_path / "models").resolve() / f"{'0' * 64}.gguf"
    other = (tmp_path / "elsewhere").resolve() / f"{'0' * 64}.gguf"
    sleeper = f"{sys.executable} -c 'import time; time.sleep(60)' -m"
    # Started through a shell that exits at once, as an agent that died leaves them: their parent is gone.
    subprocess.run(["sh", "-c", f"{sleeper} {file} & {sleeper} {other} &"], check=True)
    deadline = time.monotonic() + 5
    while len(found := backend.orphans(tmp_path / "models")) < 1 and time.monotonic() < deadline:
        time.sleep(0.05)
    assert len(found) == 1  # only the one serving this device's files
    stranger = [p for p in psutil.process_iter(["cmdline"]) if str(other) in (p.info["cmdline"] or [])]
    pool = servers(tmp_path, catalogue.GIB)
    try:
        found[0].wait(timeout=5)
        assert backend.orphans(tmp_path / "models") == []
        assert all(p.is_running() for p in stranger)  # another device's are not this one's to stop
    finally:
        for p in stranger:
            p.kill()
        asyncio.run(pool.close())


async def test_a_llama_server_of_a_running_agent_is_not_taken_for_an_orphan(tmp_path):
    pool = servers(tmp_path, catalogue.GIB)
    try:
        chat = model("chat")
        pool.release(chat, await pool.acquire(chat))
        assert backend.orphans(tmp_path / "models") == []  # its parent is this agent, a gramscii-network process
    finally:
        await pool.close()


def test_an_orphan_is_found_when_the_folder_of_the_models_is_reached_through_a_link(tmp_path):
    import subprocess
    import sys
    import time

    (tmp_path / "real" / "models").mkdir(parents=True)
    (tmp_path / "home").symlink_to(tmp_path / "real")  # as /tmp is /private/tmp on a Mac
    linked = tmp_path / "home" / "models"
    sleeper = f"{sys.executable} -c 'import time; time.sleep(60)' -m {linked / ('0' * 64 + '.gguf')}"
    subprocess.run(["sh", "-c", f"{sleeper} &"], check=True)
    deadline = time.monotonic() + 5
    while not (found := backend.orphans(linked)) and time.monotonic() < deadline:
        time.sleep(0.05)
    try:
        assert len(found) == 1  # the agent names the folder as it named it when it started them
    finally:
        for process in found:
            process.kill()
