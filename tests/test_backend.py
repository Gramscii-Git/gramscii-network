"""The llama-server processes of one device, with the stand-in for llama-server."""

import asyncio
import datetime

from conftest import STAND_IN

from gramscii_network import catalogue
from gramscii_network.backend import Busy, Files, Running, Servers
from gramscii_network.catalogue import MIB


def model(name: str) -> catalogue.Model:
    moment = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    url = f"{catalogue.HUB}/example/{name}-GGUF/resolve/{'0' * 40}/{name}-Q4_K_M.gguf"
    return catalogue.Model(name, url, "0" * 64, 100 * MIB, 2048, 0, (), moment)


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
