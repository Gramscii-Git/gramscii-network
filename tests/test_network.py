"""A network without a server: real agents on loopback, TLS between them, the stand-in llama-server."""

import asyncio
import datetime
import fcntl
import hashlib
import json
import socket
import ssl
import sys
import time
from dataclasses import replace
from types import SimpleNamespace

import psutil
import pytest
from aiohttp import ClientConnectorError, ClientOSError, ClientSession, ServerDisconnectedError, web
from conftest import WEIGHTS, Node, created, free_port, paired, tiny_model
from yarl import URL

from gramscii_network import (
    agent,
    catalogue,
    cli,
    discovery,
    door,
    hardware,
    hub,
    identity,
    keeping,
    manifest,
    peers,
    phones,
    reports,
    serving,
)
from gramscii_network.backend import Busy, Files, Full
from gramscii_network.discovery import Seen
from gramscii_network.hardware import GIB
from gramscii_network.placement import Plan


@pytest.fixture
async def trio(tmp_path, fake_hub):
    """Mac A without the model, and two devices that hold it: the one Mac A asks first, then the other."""
    tiny = await tiny_model("tiny", "tiny-Q4_K_M.gguf")
    first = created(tmp_path / "a", "home")
    others = [paired(tmp_path / name, first, None) for name in ("b", "c")]
    for me in (first, *others):
        catalogue.save(me.root, catalogue.Catalogue(()).put(tiny))
    a = await Node(first, "Mac A").start()
    lenders = [await Node(me, f"Mac {name}").start() for me, name in zip(others, "BC", strict=True)]
    for node in lenders:
        a.agent.seen(node.me.device, Seen(node.me.device, ("127.0.0.1",), node.port))
        await node.agent.keeper.download(tiny)
    await a.agent._mesh_round()
    best = a.agent.serving._lenders(tiny)[0].seen.device
    first_asked = next(node for node in lenders if node.me.device == best)
    yield a, first_asked, next(node for node in lenders if node is not first_asked), tiny
    for node in (a, *lenders):
        await node.close()


@pytest.fixture
async def mesh(tmp_path, fake_hub):
    tiny = await tiny_model("tiny", "tiny-Q4_K_M.gguf")
    first = created(tmp_path / "a", "home")
    second = paired(tmp_path / "b", first, None)
    for me in (first, second):
        catalogue.save(me.root, catalogue.Catalogue(()).put(tiny))
    a, b = await Node(first, "Mac A").start(), await Node(second, "Mac B").start()
    a.agent.seen(second.device, Seen(second.device, ("127.0.0.1",), b.port))
    b.agent.seen(first.device, Seen(first.device, ("127.0.0.1",), a.port))
    yield a, b, tiny
    await a.close()
    await b.close()


async def test_a_device_without_the_model_gets_the_answer_from_the_one_that_holds_it(mesh, fake_hub):
    a, b, tiny = mesh
    await b.agent.keeper.download(tiny)
    assert fake_hub == [tiny.file] and b.files.ready(tiny)
    await a.agent._mesh_round()
    status, device, body = await a.ask("tiny")
    assert (status, device) == (200, "Mac B")
    usage = {"prompt_tokens": 7, "completion_tokens": 3}
    weights = f"{tiny.sha256}.gguf"  # the answer names the model as the catalogue does, not by its file on Mac B
    assert body == {"weights": weights, "model": "tiny", "path": "/v1/embeddings", "input": "ciao", "usage": usage}
    assert list(b.servers.running) == ["tiny"] and b.servers.active == 0


async def test_a_device_with_the_model_answers_itself(mesh):
    a, b, tiny = mesh
    await a.agent.keeper.download(tiny)
    await b.agent.keeper.download(tiny)
    await a.agent._mesh_round()
    assert (await a.ask("tiny"))[:2] == (200, "Mac A")


async def test_a_device_without_memory_for_its_own_model_now_asks_the_network(mesh, monkeypatch):
    a, b, tiny = mesh
    await a.agent.keeper.download(tiny)
    await b.agent.keeper.download(tiny)
    await a.agent._mesh_round()

    async def no_room(model, queue):
        raise Busy(model.name)

    monkeypatch.setattr(a.servers, "acquire", no_room)
    assert (await a.ask("tiny"))[:2] == (200, "Mac B")


async def test_a_device_whose_slots_are_taken_passes_the_request_to_a_free_copy_and_none_free_queues_it_here(mesh):
    a, b, tiny = mesh
    for node in (a, b):
        await node.agent.keeper.download(tiny)
    await a.agent._mesh_round()
    held = await a.servers.acquire(tiny)  # a request of an app of Mac A takes the only slot of its copy
    assert (await a.ask("tiny"))[:2] == (200, "Mac B")
    await b.servers.acquire(tiny)  # and one takes Mac B's
    assert (await a.ask("tiny"))[:2] == (200, "Mac A")  # no copy has a slot free: it waits in Mac A's own
    assert a.servers.running["tiny"].active == b.servers.running["tiny"].active == 1
    a.servers.release(tiny, held)
    async with ClientSession() as session:
        async with session.get(f"http://127.0.0.1:{a.gateway.port}/network") as response:
            counts = (await response.json())["requests"]
    answered = {
        account["name"]: (account["requests"], account["read"], account["written"]) for account in counts["answered"]
    }
    assert answered == {"Mac A": (1, 7, 3), "Mac B": (1, 7, 3)}  # one each, as the stand-in says it read and wrote
    assert (counts["elsewhere"], counts["queued"]) == (1, 1)
    lent = b.agent.serving.ledger
    assert lent.lent[a.me.device].requests == 1 and lent.events["declined"] == 1


async def test_a_conversation_goes_back_to_the_device_that_answered_it_while_that_one_has_a_slot_free(
    trio, monkeypatch
):
    a, first_asked, other, tiny = trio
    opening = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Ciao"}]
    held = await first_asked.servers.acquire(tiny)
    assert (await a.ask("tiny", opening))[:2] == (200, other.agent.machine.name)
    first_asked.servers.release(tiny, held)
    later = [*opening, {"role": "assistant", "content": "Ciao!"}, {"role": "user", "content": "Come va?"}]
    assert (await a.ask("tiny", later))[:2] == (200, other.agent.machine.name)
    assert (await a.ask("tiny", [{"role": "user", "content": "Altro"}]))[:2] == (
        200,
        first_asked.agent.machine.name,
    )
    await other.servers.acquire(tiny)  # once its slot is taken, the conversation goes on where one is free
    assert (await a.ask("tiny", later))[:2] == (200, first_asked.agent.machine.name)
    monkeypatch.setattr(serving, "WAIT", 1)
    await first_asked.servers.acquire(tiny)  # no copy has a slot free: it waits in the one that answered it
    assert (await a.ask("tiny", later))[:2] == (200, first_asked.agent.machine.name)
    assert (await a.ask("tiny"))[0] == 200
    assert len(a.agent.serving.recent) == 2  # the two conversations: embeddings are of none
    monkeypatch.setattr(serving, "REMEMBERED", 1)
    await a.ask("tiny", [{"role": "user", "content": "Ancora"}])
    assert list(a.agent.serving.recent.values()) == [first_asked.me.device]


async def test_a_conversation_its_app_names_goes_back_to_the_device_that_answered_it(trio):
    a, first_asked, other, tiny = trio
    held = await first_asked.servers.acquire(tiny)
    for named in ({"prompt_cache_key": "agent-1"}, {"headers": {"X-Session-Affinity": "agent-2"}}):
        assert (await a.ask("tiny", [{"role": "user", "content": "Uno"}], **named))[:2] == (
            200,
            other.agent.machine.name,
        )
    first_asked.servers.release(tiny, held)
    for named in ({"prompt_cache_key": "agent-1"}, {"headers": {"X-Session-Affinity": "agent-2"}}):
        # other messages, the same name: the same conversation
        assert (await a.ask("tiny", [{"role": "user", "content": "Due"}], **named))[:2] == (
            200,
            other.agent.machine.name,
        )
    assert (await a.ask("tiny", [{"role": "user", "content": "Due"}]))[:2] == (200, first_asked.agent.machine.name)


async def test_add_and_remove_with_plan_say_what_the_plan_would_become_and_change_nothing(mesh, monkeypatch, capsys):
    a, b, tiny = mesh
    await b.agent.keeper.download(tiny)
    await a.agent._mesh_round()
    monkeypatch.setenv("GRAMSCII_NETWORK_HOME", str(a.me.root))
    monkeypatch.setattr(cli.network, "gateway_port", lambda root: a.gateway.port)
    kept = (a.me.root / "catalogue.json").read_text()

    def typed(*words: str) -> str:
        monkeypatch.setattr(sys, "argv", ["gramscii-network", *words])
        cli.main()
        return capsys.readouterr().out

    added = await asyncio.to_thread(
        typed, "add", "example/tiny-GGUF", "--file", "small-Q8_0.gguf", "--name", "small", "--arg=-fa=on", "--plan"
    )
    monkeypatch.setattr(cli.network, "GB", 1)  # sizes in bytes
    drafted = await asyncio.to_thread(
        typed,
        "add",
        "example/tiny-GGUF",
        "--file",
        "small-Q8_0.gguf",
        "--name",
        "fast",
        "--draft",
        "example/tiny-GGUF",
        "--draft-file",
        "tiny-Q4_K_M.gguf",
        "--plan",
    )  # the draft kind is named for it
    both = len(WEIGHTS["small-Q8_0.gguf"]) + len(WEIGHTS["tiny-Q4_K_M.gguf"])
    assert f"Mac A would keep fast, downloading {both}.0 GB" in drafted and "Mac B would keep fast" in drafted
    assert "Mac A would keep small, downloading" in added and "Mac B would keep small, downloading" in added
    removed = await asyncio.to_thread(typed, "remove", "tiny", "--plan")
    assert "Mac B would delete the file of tiny a day after seeing it removed." in removed
    assert "Mac A would delete" not in removed and "Nothing was changed." in removed
    assert (a.me.root / "catalogue.json").read_text() == kept and [m.name for m in a.agent.catalogue.models] == ["tiny"]


async def test_the_gateway_waits_a_while_for_a_busy_device_then_says_when_to_ask_again(mesh, monkeypatch):
    a, b, tiny = mesh
    for node in (a, b):
        await node.agent.keeper.download(tiny)
    await a.agent._mesh_round()
    a.servers.binary = "/usr/bin/false"  # Mac A's own copy does not load
    spawn, spawned = a.servers._spawn, []

    async def counted(model):
        spawned.append(model.name)
        return await spawn(model)

    monkeypatch.setattr(a.servers, "_spawn", counted)
    free = asyncio.Event()
    monkeypatch.setattr(b.agent, "lending", free.is_set)  # Mac B's owner keeps it busy for a second and a half
    asyncio.get_running_loop().call_later(1.5, free.set)
    started = time.monotonic()
    assert (await a.ask("tiny"))[:2] == (200, "Mac B")
    assert time.monotonic() - started >= 1.5 and spawned == ["tiny"]  # the copy that did not load is not tried again
    ledger = a.agent.serving.ledger
    assert ledger.events["waited"] == 1 and 1.5 <= ledger.longest < serving.WAIT
    free.clear()
    monkeypatch.setattr(serving, "WAIT", 1)
    async with ClientSession() as session:
        url = f"http://127.0.0.1:{a.gateway.port}/v1/embeddings"
        async with session.post(url, json={"model": "tiny", "input": "ciao"}) as response:
            assert response.status == 503 and response.headers["Retry-After"] == "1"
    assert ledger.events["refused_busy"] == 1


async def test_the_gateway_waits_for_a_device_whose_owner_keeps_it_busy_when_it_alone_holds_the_model(
    mesh, monkeypatch
):
    a, b, tiny = mesh
    await b.agent.keeper.download(tiny)
    monkeypatch.setattr(b.agent, "lending", lambda: False)  # its owner is at work
    await a.agent._mesh_round()
    seen = a.agent.peers[b.me.device].state
    assert seen["lending"] is False and seen["ready"] == ["tiny"]
    monkeypatch.setattr(serving, "WAIT", 1)
    async with ClientSession() as session:
        url = f"http://127.0.0.1:{a.gateway.port}/v1/embeddings"
        async with session.post(url, json={"model": "tiny", "input": "ciao"}) as response:
            assert response.status == 503 and response.headers["Retry-After"] == "1"
    monkeypatch.setattr(b.agent, "lending", lambda: True)
    asyncio.get_running_loop().call_later(0.5, lambda: seen.update(lending=True))  # what its next state says
    monkeypatch.setattr(serving, "WAIT", 5)
    assert (await a.ask("tiny"))[:2] == (200, "Mac B")
    assert a.agent.serving.ledger.events["waited"] == 1
    await a.agent.keeper.download(tiny)
    assert a.agent.serving._resting(tiny, here=False)  # a phone's request while this device, which lends, does not now
    monkeypatch.setattr(a.agent, "settings", replace(a.agent.settings, lend="never"))
    assert not a.agent.serving._resting(tiny, here=False)  # one that never lends is not waited for


async def test_the_gateway_asks_a_busy_device_again_less_and_less_often(mesh, monkeypatch):
    a, b, tiny = mesh
    await b.agent.keeper.download(tiny)
    await a.agent._mesh_round()
    monkeypatch.setattr(b.agent, "lending", lambda: False)  # busy since its state was read: it declines each time
    monkeypatch.setattr(serving, "PAUSE", 0.25)
    monkeypatch.setattr(serving, "WAIT", 2)
    assert (await a.ask("tiny"))[0] == 503
    assert b.agent.serving.ledger.events["declined"] <= 5  # at 0, 0.25, 0.75 and 1.75 seconds, and at the end


async def test_a_device_that_says_full_to_a_request_that_may_queue_is_waited_for_as_a_busy_one(mesh, monkeypatch):
    a, b, tiny = mesh
    await b.agent.keeper.download(tiny)
    await a.agent._mesh_round()

    async def always_full(model, queue=True):  # a device that should not say so
        raise Full(model.name)

    monkeypatch.setattr(b.servers, "acquire", always_full)
    monkeypatch.setattr(serving, "WAIT", 2)
    status, _, body = await asyncio.wait_for(a.ask("tiny"), 10)
    assert status == 503 and "busy now" in body["error"]["message"]
    assert b.agent.serving.ledger.events["declined"] <= 6  # twice a round, for three rounds


async def test_the_gateway_does_not_wait_for_a_model_no_device_can_load(mesh):
    a, b, tiny = mesh
    for node in (a, b):
        await node.agent.keeper.download(tiny)
        node.servers.binary = "/usr/bin/false"
    await a.agent._mesh_round()
    started = time.monotonic()
    async with ClientSession() as session:
        url = f"http://127.0.0.1:{a.gateway.port}/v1/embeddings"
        async with session.post(url, json={"model": "tiny", "input": "ciao"}) as response:
            assert response.status == 503 and "Retry-After" not in response.headers
            assert "no free device" in (await response.json())["error"]["message"]
    assert time.monotonic() - started < serving.WAIT
    assert a.agent.serving.ledger.events["refused"] == 1 and a.agent.serving.ledger.events["refused_busy"] == 0


async def test_a_device_whose_llama_server_does_not_know_a_model_s_options_neither_takes_nor_serves_it(
    mesh, caplog, monkeypatch, capsys
):
    a, b, tiny = mesh
    fast = replace(tiny, flags=("--spec-type", "ngram-mod"), changed=catalogue.now())
    for node in (a, b):
        node.agent.catalogue = node.agent.catalogue.put(fast)
        catalogue.save(node.me.root, node.agent.catalogue)
        await node.agent.keeper.download(fast)
    b.servers.options -= {"--spec-type"}  # an older llama-server
    await a.agent._mesh_round()
    await b.agent._mesh_round()
    assert "--spec-type" in a.agent.state()["options"] and "--spec-type" not in b.agent.state()["options"]
    assert a.agent.peers[b.me.device].state["ready"] == [] and b.files.ready(fast)  # its file is here, unused
    assert a.agent.plan.holds == b.agent.plan.holds == {a.me.device: ("tiny",), b.me.device: ()}
    assert (await b.ask("tiny"))[:2] == (200, "Mac A")  # its own apps are answered by the device that runs it
    assert b.servers.running == {} and "does not know" not in caplog.text  # nor did it try
    monkeypatch.setenv("GRAMSCII_NETWORK_HOME", str(a.me.root))
    monkeypatch.setattr(cli.network, "gateway_port", lambda root: a.gateway.port)
    monkeypatch.setattr(sys, "argv", ["gramscii-network", "status"])
    await asyncio.to_thread(cli.main)
    lines: dict[str, str] = {}  # each device's first line, which describes it; the plan names it again after
    for line in capsys.readouterr().out.splitlines():
        if " [" in line:
            lines.setdefault(line.split(" [")[0].strip(), line)
    assert lines["Mac B"].endswith("; its llama-server does not know the options of: tiny")
    assert "does not know" not in lines["Mac A"]


async def test_a_model_with_a_draft_model_has_both_files_downloaded_and_drafts_with_the_device_s_copy(mesh, fake_hub):
    a, b, tiny = mesh
    async with ClientSession() as session:
        draft, _ = await hub.weights(session, "example/tiny-GGUF", "small-Q8_0.gguf")
    drafted = replace(tiny, flags=("--spec-type", "draft-simple"), changed=catalogue.now(), draft=draft)
    for node in (a, b):
        node.agent.catalogue = node.agent.catalogue.put(drafted)
    await b.agent.keeper.download(drafted)
    assert sorted(fake_hub) == sorted([tiny.file, draft.file]) and b.files.complete(drafted)
    await a.agent._mesh_round()
    status, device, body = await a.ask("tiny")
    assert (status, device) == (200, "Mac B") and body["draft"] == f"{draft.sha256}.gguf"


async def _drafted(tiny, **fields):
    """Tiny with a draft model: small's file."""
    async with ClientSession() as session:
        draft, _ = await hub.weights(session, "example/tiny-GGUF", "small-Q8_0.gguf")
    return replace(tiny, flags=("--spec-type", "draft-simple"), changed=catalogue.now(), draft=draft, **fields)


async def test_a_device_with_a_model_s_own_file_alone_downloads_its_draft_model_before_serving_it(
    mesh, fake_hub, monkeypatch
):
    a, b, tiny = mesh
    await b.agent.keeper.download(tiny)  # the model's own file, from before it drafted
    drafted = await _drafted(tiny)
    for node in (a, b):
        node.agent.catalogue = node.agent.catalogue.put(drafted)
    assert "tiny" not in b.agent.ready()
    said = b.agent.ready
    monkeypatch.setattr(b.agent, "ready", lambda: ["tiny"])  # a state that said it ready
    await a.agent._mesh_round()
    status, device, _ = await a.ask("tiny")
    assert status != 200 and device is None and not b.agent.servers.running  # B loads no model without its draft
    monkeypatch.setattr(b.agent, "ready", said)
    b.agent.plan, b.agent.steady = Plan({b.me.device: ("tiny",)}, ()), agent.STEADY  # a share that stayed the same
    monkeypatch.setattr(agent, "POLL", 0.01)
    fetching = asyncio.create_task(b.agent.fetch())
    try:
        for _ in range(1000):
            if b.files.complete(drafted):
                break
            await asyncio.sleep(0.01)
    finally:
        fetching.cancel()
    assert b.files.complete(drafted) and fake_hub == [tiny.file, drafted.draft.file]


async def test_a_device_deletes_the_draft_model_of_a_removed_model(mesh, fake_hub, monkeypatch):
    a, _, tiny = mesh
    drafted = await _drafted(tiny)
    a.agent.catalogue = a.agent.catalogue.put(drafted)
    await a.agent.keeper.download(drafted)
    a.agent.catalogue = a.agent.catalogue.remove("tiny")
    monkeypatch.setattr(keeping, "GRACE", 0)
    a.agent.keeper.prune()
    assert not a.files.path(drafted.weights).exists() and not a.files.path(drafted.draft).exists()


async def test_a_device_makes_room_for_a_draft_model_with_the_draft_models_it_holds_for_nothing(
    mesh, fake_hub, monkeypatch
):
    a, b, tiny = mesh
    new = await _drafted(tiny)
    unused = replace(new.draft, sha256="d" * 64)  # the draft model of a removed model
    needed = replace(new.draft, sha256="e" * 64)  # the draft model of a model this device keeps, B too
    gone = replace(new, name="gone", sha256="c" * 64, draft=unused)
    kept = replace(new, name="kept", sha256="f" * 64, draft=needed)
    a.agent.catalogue = a.agent.catalogue.put(new).put(kept).put(gone).remove("gone")
    await a.agent.keeper.download(tiny)  # the new model's own file is here, its draft model's not yet
    for weights in (unused, needed, kept.weights):
        a.files.path(weights).write_bytes(b"0" * weights.bytes)
        a.files.marker(weights).write_text(weights.sha256)
    monkeypatch.setattr(b.agent, "ready", lambda: ["kept"])
    await a.agent._mesh_round()
    a.agent.plan = Plan({a.me.device: ("tiny", "kept")}, ())
    room = {"after": new.draft.bytes}  # what deleting the unused draft model frees
    monkeypatch.setattr(
        hardware, "disk_free", lambda path: hardware.DISK_RESERVE + room["after"] * (not a.files.path(unused).exists())
    )
    assert a.agent.keeper.make_room(new)  # its draft model's bytes are still to come
    assert not a.files.path(unused).exists() and a.files.ready(needed) and a.files.ready(kept.weights)
    room["after"] = 0
    assert not a.agent.keeper.make_room(new) and a.files.ready(needed)  # what its share needs stays


async def test_a_device_that_declines_passes_the_request_to_the_next_one(tmp_path, fake_hub, monkeypatch):
    tiny = await tiny_model("tiny", "tiny-Q4_K_M.gguf")
    first = created(tmp_path / "a", "home")
    others = [paired(tmp_path / name, first, None) for name in ("b", "c")]
    for me in (first, *others):
        catalogue.save(me.root, catalogue.Catalogue(()).put(tiny))
    a = await Node(first, "Mac A").start()
    lenders = [await Node(me, f"Mac {name}").start() for me, name in zip(others, "BC", strict=True)]
    try:
        for node in lenders:
            a.agent.seen(node.me.device, Seen(node.me.device, ("127.0.0.1",), node.port))
            await node.agent.keeper.download(tiny)
        await a.agent._mesh_round()
        asked_first = a.agent.serving._lenders(tiny)[0].seen.device
        declining = next(node for node in lenders if node.me.device == asked_first)
        answering = next(node for node in lenders if node is not declining)
        monkeypatch.setattr(declining.agent, "lending", lambda: False)  # its owner got busy after it said it lends
        assert (await a.ask("tiny"))[:2] == (200, answering.agent.machine.name)
    finally:
        for node in (a, *lenders):
            await node.close()


async def test_a_device_that_does_not_lend_is_not_asked(tmp_path, fake_hub):
    tiny = await tiny_model("tiny", "tiny-Q4_K_M.gguf")
    first = created(tmp_path / "a", "home")
    second = paired(tmp_path / "b", first, None)
    for me in (first, second):
        catalogue.save(me.root, catalogue.Catalogue(()).put(tiny))
    a, b = await Node(first, "Mac A").start(), await Node(second, "Mac B", lend="never").start()
    try:
        a.agent.seen(second.device, Seen(second.device, ("127.0.0.1",), b.port))
        await b.agent.keeper.download(tiny)
        await a.agent._mesh_round()
        status, _, body = await a.ask("tiny")
        assert status == 503 and "no free device" in body["error"]["message"]
        assert b.servers.running == {}
    finally:
        await a.close()
        await b.close()


async def test_a_model_outside_the_catalogue_or_a_body_that_names_none_is_refused(mesh):
    a, _, _ = mesh
    status, _, body = await a.ask("somebody-elses-model")
    assert status == 404 and body["error"]["type"] == "model_not_found"
    async with ClientSession() as session:
        url = f"http://127.0.0.1:{a.gateway.port}/v1/embeddings"
        async with session.post(url, json=["tiny"]) as response:
            assert response.status == 400 and "not a JSON object" in (await response.json())["error"]["message"]


async def test_the_disk_budget_stays_the_same_while_a_model_fills_the_disk(mesh):
    a, _, tiny = mesh
    before = a.agent.device().disk
    a.files.partial(tiny).write_bytes(WEIGHTS[tiny.file][:100])  # a download under way
    assert a.agent.device().disk == before
    await a.agent.keeper.download(tiny)
    assert a.files.ready(tiny) and a.agent.device().disk == before


async def test_an_interrupted_download_goes_on_from_where_it_stopped(mesh, fake_hub):
    a, _, tiny = mesh
    half = len(WEIGHTS[tiny.file]) // 2
    a.files.partial(tiny).write_bytes(WEIGHTS[tiny.file][:half])
    await a.agent.keeper.download(tiny)
    assert a.files.ready(tiny) and fake_hub == [f"{tiny.file} from {half}"]


async def test_a_device_lends_while_its_owner_leaves_it_free_whatever_its_own_models_take(tmp_path, monkeypatch):
    node = await Node(created(tmp_path / "a", "home"), "Mac A", lend="when-free").start()
    try:
        monkeypatch.setattr(psutil, "cpu_count", lambda: 10)
        monkeypatch.setattr(psutil, "cpu_percent", lambda interval=None: 90.0)
        monkeypatch.setattr(hardware, "gpu_use", lambda accelerator, own: (5.0, 0))
        monkeypatch.setattr(node.servers, "cpu", lambda: 850.0)  # its llama-servers take 85 of the 90 percent
        await node.agent.measure()
        assert node.agent.lending()
        monkeypatch.setattr(node.servers, "cpu", lambda: 0.0)  # the 90 percent is the owner's
        await node.agent.measure()
        assert not node.agent.lending()
        monkeypatch.setattr(psutil, "cpu_percent", lambda interval=None: 10.0)
        monkeypatch.setattr(hardware, "gpu_use", lambda accelerator, own: (95.0, 7 * GIB))  # a render on the GPU
        await node.agent.measure()
        assert not node.agent.lending() and node.servers.owner_memory == 7 * GIB
    finally:
        await node.close()


async def test_a_device_whose_work_fails_stops_and_says_why(tmp_path, monkeypatch, caplog):
    me = created(tmp_path / "a", "home")
    settings = (me.root / "settings.toml").read_text()
    for name, default in (
        ("peer_port", 8470),
        ("gateway_port", 8471),
        ("phone_port", 8472),
        ("certificate_port", 8473),
    ):
        settings = settings.replace(f"{name} = {default}", f"{name} = {free_port()}")
    (me.root / "settings.toml").write_text(settings)

    async def broken(self):
        raise RuntimeError("the network view broke")

    async def quiet(self):
        return None

    monkeypatch.setattr(agent.Agent, "watch", broken)
    monkeypatch.setattr(agent.Agent, "announce", quiet)
    monkeypatch.setattr(phones.Phones, "built", staticmethod(lambda: False))  # a copy of the code without the app
    with pytest.raises(SystemExit, match="the network view broke"):
        await asyncio.wait_for(agent.run(me.root), 30)
    assert "the phone app is not built" in caplog.text


async def test_a_model_added_on_one_device_reaches_the_other_and_both_plan_the_same(mesh, fake_hub):
    a, b, _ = mesh
    small = await tiny_model("small", "small-Q8_0.gguf")
    catalogue.save(a.me.root, catalogue.load(a.me.root).put(small))
    await a.agent._refresh()
    await b.agent._mesh_round()
    assert [model.name for model in b.agent.catalogue.models] == ["tiny", "small"]
    await a.agent._mesh_round()
    await b.agent._mesh_round()
    assert a.agent.catalogue.digest == b.agent.catalogue.digest and a.agent.plan == b.agent.plan
    assert set(a.agent.plan.holds) == {a.me.device, b.me.device}


async def test_a_device_of_another_network_cannot_read_or_ask(mesh, tmp_path):
    _, b, _ = mesh
    stranger = identity.create(tmp_path / "c", "neighbour", server=False)
    async with ClientSession() as session:
        with pytest.raises(ClientConnectorError):
            await session.get(
                f"https://127.0.0.1:{b.port}/state",
                ssl=stranger.context(server=False),
                server_hostname=identity.hostname(b.me.device),
            )


async def test_a_device_is_checked_against_the_id_it_announced(mesh):
    a, b, _ = mesh
    async with ClientSession() as session:
        with pytest.raises(ClientConnectorError) as raised:
            await session.get(
                f"https://127.0.0.1:{b.port}/state",
                ssl=a.me.context(server=False),
                server_hostname=identity.hostname("someone-else"),
            )
    assert isinstance(raised.value.os_error, ssl.SSLCertVerificationError)


async def test_the_door_refuses_a_client_without_the_network_certificate(mesh, tmp_path):
    _, b, _ = mesh
    stranger = identity.create(tmp_path / "c", "neighbour", server=False)
    # Clients that skip every check of their own, one with no certificate and one with another network's:
    # only the door's own check can stop them.
    for chain in (None, stranger):
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
        if chain is not None:
            context.load_cert_chain(chain.root / "device.pem", chain.root / "device.key")
        async with ClientSession() as session:
            with pytest.raises((ClientConnectorError, ClientOSError, ServerDisconnectedError)):
                async with session.get(f"https://127.0.0.1:{b.port}/state", ssl=context) as response:
                    await response.read()


async def test_a_device_that_speaks_for_another_is_not_believed(mesh, monkeypatch):
    a, b, _ = mesh
    monkeypatch.setattr(b.agent, "state", lambda: {**type(b.agent).state(b.agent), "device": "someone-else"})
    await a.agent._mesh_round()
    assert a.agent.peers[b.me.device].state is None
    assert set(a.agent.plan.holds) <= {a.me.device}


async def test_a_device_the_manifest_does_not_declare_is_neither_asked_nor_answered(mesh, tmp_path, caplog):
    a, b, _ = mesh
    # Made with the network's own key, so its certificate is genuine, but never paired: the manifest lacks it.
    key, public = identity.device_key()
    undeclared = identity.join(tmp_path / "u", a.me.bundle(public, None, "computer"), key)
    async with ClientSession() as session:
        for _ in range(2):
            async with session.get(
                f"https://127.0.0.1:{b.port}/state",
                ssl=undeclared.context(server=False),
                server_hostname=identity.hostname(b.me.device),
            ) as response:
                assert response.status == 403
    assert caplog.text.count(f"device {undeclared.device}, from 127.0.0.1, is not admitted") == 1
    (tmp_path / "u" / "manifest.json").write_text((a.me.root / "manifest.json").read_text())
    intruder = await Node(undeclared, "Intruder").start()
    try:
        a.agent.seen(undeclared.device, Seen(undeclared.device, ("127.0.0.1",), intruder.port))
        for _ in range(2):
            await a.agent._mesh_round()
        assert a.agent.peers[undeclared.device].state is None
        assert undeclared.device not in a.agent.plan.holds
        assert caplog.text.count(f"device {undeclared.device} is not admitted by the manifest") == 1
    finally:
        await intruder.close()


async def test_revoking_a_device_without_a_server_hands_a_new_key_to_the_devices_that_stay(tmp_path):
    first = created(tmp_path / "a", "home")
    second = paired(tmp_path / "b", first, None)
    third = paired(tmp_path / "c", first, None)
    away = paired(tmp_path / "d", first, None)  # paired, then switched off
    nodes = [await Node(me, name).start() for me, name in ((first, "Mac A"), (second, "Mac B"), (third, "Mac C"))]
    a, b, c = nodes
    try:
        seen = {node.me.device: Seen(node.me.device, ("127.0.0.1",), node.port) for node in nodes}
        for node in nodes:
            for device, where in seen.items():
                if device != node.me.device:
                    node.agent.seen(device, where)
        for node in nodes:
            await node.agent._mesh_round()
        async with ClientSession() as session:
            others = {device: where for device, where in seen.items() if device not in (a.me.device, c.me.device)}
            answered = await peers.answering(a.me, session, others)
            assert answered == [b.me.device]
            assert await peers.rekey(a.me, session, {c.me.device}, answered, seen) == ([b.me.device], [])
        for task in list(b.agent.background):
            await task
        await a.agent._refresh()
        held = manifest.load(a.me.root)
        assert held.admits(b.me.device) and not held.admits(c.me.device) and not held.admits(away.device)
        assert manifest.load(b.me.root).digest == held.digest
        assert a.me.network_id == b.me.network_id != c.me.network_id
        # The devices that stay talk with the new key; the revoked one reaches nobody.
        assert await peers.call(a.agent.session, a.agent.client_ssl, seen[b.me.device], "GET", "/state")
        assert await peers.call(b.agent.session, b.agent.client_ssl, seen[a.me.device], "GET", "/state")
        for device in (a.me.device, b.me.device):
            assert await peers.call(c.agent.session, c.agent.client_ssl, seen[device], "GET", "/state") is None
    finally:
        for node in nodes:
            await node.close()


@pytest.mark.parametrize("gone_at_once", [False, True])
async def test_a_model_that_does_not_load_here_or_on_a_lender_is_asked_of_the_next_device(
    tmp_path, fake_hub, monkeypatch, gone_at_once
):
    if gone_at_once:  # llama-server stops before its processor time can be measured

        def gone(pid: int):
            raise psutil.NoSuchProcess(pid)

        monkeypatch.setattr(psutil, "Process", gone)
    tiny = await tiny_model("tiny", "tiny-Q4_K_M.gguf")
    first = created(tmp_path / "a", "home")
    others = [paired(tmp_path / name, first, None) for name in ("b", "c")]
    for me in (first, *others):
        catalogue.save(me.root, catalogue.Catalogue(()).put(tiny))
    a = await Node(first, "Mac A").start()
    lenders = [await Node(me, f"Mac {name}").start() for me, name in zip(others, "BC", strict=True)]
    try:
        await a.agent.keeper.download(tiny)
        for node in lenders:
            a.agent.seen(node.me.device, Seen(node.me.device, ("127.0.0.1",), node.port))
            await node.agent.keeper.download(tiny)
        await a.agent._mesh_round()
        asked_first = a.agent.serving._lenders(tiny)[0].seen.device
        failing = next(node for node in lenders if node.me.device == asked_first)
        answering = next(node for node in lenders if node is not failing)
        for node in (a, failing):
            node.servers.binary = "/usr/bin/false"  # its llama-server stops while it loads the model
        assert (await a.ask("tiny"))[:2] == (200, answering.agent.machine.name)
    finally:
        for node in (a, *lenders):
            await node.close()


async def test_a_device_whose_state_is_malformed_or_of_another_protocol_is_not_believed(mesh, monkeypatch, caplog):
    a, b, _ = mesh
    await a.agent._mesh_round()
    assert a.agent.peers[b.me.device].state
    whole = b.agent.state
    monkeypatch.setattr(agent, "MISSES", 1)
    assert a.agent.peers[b.me.device].state["llama"] == "0 (stand-in)"
    wrongs = [
        {"protocol": 2},
        {"options": None},
        {"options": ["--embedding", 1]},
        {"accelerator": "tpu"},
        {"memory": "a lot"},
        {"ready": [1]},
        {"downloads": None},
        {"llama": None},
    ]
    for wrong in wrongs:
        monkeypatch.setattr(b.agent, "state", lambda wrong=wrong: {**whole(), **wrong})
        await a.agent._mesh_round()  # neither the round nor the plan it makes stops this device
        assert a.agent.peers[b.me.device].state is None
    monkeypatch.setattr(b.agent, "state", lambda: {key: value for key, value in whole().items() if key != "disk"})
    await a.agent._mesh_round()
    assert a.agent.peers[b.me.device].state is None
    assert "speaks protocol 2" in caplog.text and "its disk is None" in caplog.text
    monkeypatch.setattr(b.agent, "state", lambda: {**whole(), "device": a.me.device})  # B speaks for A
    for _ in range(2):
        await a.agent._mesh_round()
        assert a.agent.peers[b.me.device].state is None
    assert caplog.text.count(f"device {b.me.device} spoke for {a.me.device}") == 1


async def test_the_gateway_answers_no_page_of_another_site(mesh):
    a, _, _ = mesh
    url = f"http://127.0.0.1:{a.gateway.port}/v1/models"
    async with ClientSession() as session:
        for headers in ({}, {"Origin": "http://localhost:3000"}):  # an app of this device, a page it serves itself
            async with session.get(url, headers=headers) as response:
                assert response.status == 200
        for headers in ({"Origin": "https://somewhere.example"}, {"Origin": "null"}, {"Host": "rebound.example"}):
            async with session.get(url, headers=headers) as response:
                assert response.status == 403


async def test_a_device_deletes_only_its_own_files_a_day_after_it_saw_their_model_removed(mesh):
    a, _, tiny = mesh
    await a.agent.keeper.download(tiny)
    root, keeper = a.files.root, a.agent.keeper
    others = [root / "tiny-Q4_K_M.gguf", root / f"{tiny.sha256}.gguf.backup", root / f"{'e' * 64}.gguf"]
    for path in others:  # the owner's files, and one of a model whose entry has not arrived yet
        path.write_bytes(b"weights")

    def a_day_passes() -> None:
        keeper.removed = {sha256: since - keeping.GRACE for sha256, since in keeper.removed.items()}

    two_days_ago = datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=2)
    backdated = replace(tiny, changed=two_days_ago.strftime(catalogue.MOMENT), removed=True)
    a.agent.catalogue = catalogue.Catalogue((backdated,))  # a removal dated two days ago, seen now
    keeper.prune()
    assert a.files.ready(tiny)  # the day is counted from now: it may be added back
    a_day_passes()
    a.agent.catalogue = a.agent.catalogue.put(replace(tiny, name="twin"))
    keeper.prune()
    assert a.files.ready(tiny)  # twin has the same weights
    a.agent.catalogue = a.agent.catalogue.remove("twin")
    keeper.prune()
    assert a.files.ready(tiny)  # removed again, seen again now
    a_day_passes()
    with (root / f"{tiny.sha256}.gguf.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # a download in progress
        keeper.prune()
        assert a.files.ready(tiny)
    keeper.prune()
    assert sorted(root.iterdir()) == sorted(others)


async def test_the_day_after_a_removal_goes_on_across_a_restart_and_a_sleep(mesh):
    a, _, tiny = mesh
    await a.agent.keeper.download(tiny)
    a.agent.catalogue = a.agent.catalogue.remove("tiny")
    a.agent.keeper.prune()
    kept = a.me.root / keeping.SEEN
    seen = json.loads(kept.read_text())[tiny.sha256]
    assert abs(seen - time.time()) < 60  # by the clock that runs on while the device sleeps
    kept.write_text(json.dumps({tiny.sha256: seen - keeping.GRACE}))  # a day has passed, the device asleep or off
    a.agent.keeper = keeping.Keeper(a.agent)  # and it starts again
    assert a.files.ready(tiny)
    a.agent.keeper.prune()
    assert not a.files.ready(tiny)


async def test_a_device_deletes_the_file_of_a_model_removed_while_it_runs(mesh, monkeypatch):
    a, _, tiny = mesh
    await a.agent.keeper.download(tiny)
    catalogue.save(a.me.root, catalogue.load(a.me.root).remove("tiny"))  # as `remove` writes it
    monkeypatch.setattr(agent, "POLL", 0.01)
    monkeypatch.setattr(keeping, "GRACE", 0)
    watching = asyncio.create_task(a.agent.watch())
    try:
        for _ in range(1000):
            if not a.files.path(tiny).exists():
                break
            await asyncio.sleep(0.01)
    finally:
        watching.cancel()
    assert not a.files.path(tiny).exists()


async def test_a_device_makes_room_for_its_share_with_the_files_it_holds_for_nothing(mesh, monkeypatch):
    a, b, tiny = mesh
    small = await tiny_model("small", "small-Q8_0.gguf")
    other = replace(small, name="other", sha256="e" * 64)
    gone = replace(small, name="gone", sha256="d" * 64)
    a.agent.catalogue = a.agent.catalogue.put(small).put(other).put(gone).remove("gone")
    b.agent.catalogue = b.agent.catalogue.put(small)
    await b.agent.keeper.download(small)  # Mac A does not know it yet
    await a.agent.keeper.download(small)
    a.files.partial(other).write_bytes(b"half done")  # a download the plan stopped
    a.files.path(gone).write_bytes(b"go")  # the file of a removed model, the smallest
    mine = Plan({a.me.device: ("tiny",)}, ())  # small and other went to other devices
    a.agent.plan = mine
    room = {"free": 10 * GIB}

    def free(path) -> int:
        return hardware.DISK_RESERVE + room["free"]

    monkeypatch.setattr(hardware, "disk_free", free)
    assert a.agent.keeper.make_room(tiny)  # room enough: nothing goes
    assert a.files.ready(small) and a.files.partial(other).exists() and a.files.path(gone).exists()
    room["free"] = 0
    monkeypatch.setattr(hardware, "disk_free", lambda path: free(path) + 10 * GIB * (not a.files.path(gone).exists()))
    assert a.agent.keeper.make_room(tiny)  # a removed model's file goes first, though it is not the largest
    assert not a.files.path(gone).exists() and a.files.ready(small) and a.files.partial(other).exists()
    monkeypatch.setattr(hardware, "disk_free", free)
    with (a.files.root / f"{other.sha256}.gguf.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # a download holds it: it stays
        assert not a.agent.keeper.make_room(tiny) and a.files.partial(other).exists()
    await a.agent.keeper.download(tiny)  # small's file is the network's only ready copy: it stays, and tiny waits
    assert a.files.ready(small) and not a.files.partial(other).exists() and not a.files.ready(tiny)
    assert a.agent.state()["stalled"] == ["tiny"]
    b.agent.settings = replace(b.agent.settings, lend="never")
    await a.agent._mesh_round()  # Mac A learns that Mac B holds small ready, but lends nothing
    a.agent.plan = mine
    assert not a.agent.keeper.make_room(tiny) and a.files.ready(small)
    b.agent.settings = replace(b.agent.settings, lend="when-free")
    await a.agent._mesh_round()  # and now lends it
    a.agent.plan = mine
    a.servers.running["small"] = SimpleNamespace(model=small)  # loaded here: it stays
    assert not a.agent.keeper.make_room(tiny) and a.files.ready(small)
    del a.servers.running["small"]
    a.files.partial(other).write_bytes(b"half done")
    monkeypatch.setattr(hardware, "disk_free", lambda path: free(path) + 10 * GIB * (not a.files.path(small).exists()))
    a.agent.keeper = keeping.Keeper(a.agent)
    await a.agent.keeper.download(tiny)  # the largest goes first, and is enough
    assert a.files.ready(tiny) and a.files.partial(other).exists()
    assert not a.files.path(small).exists() and not a.files.marker(small).exists()


async def test_the_gateway_logs_a_bounded_number_of_refused_pages_and_counts_the_rest(mesh, monkeypatch, caplog):
    a, _, _ = mesh
    monkeypatch.setattr(reports, "LIMIT", 3)
    foreign = a.agent.serving.foreign

    async def visit(index: int) -> None:  # a page that changes its host name at every request
        async with ClientSession() as session:
            headers = {"Host": f"rebound-{index}.example"}
            async with session.get(f"http://127.0.0.1:{a.gateway.port}/v1/models", headers=headers) as response:
                assert response.status == 403

    for index in range(10):
        await visit(index)
    assert caplog.text.count("the gateway refused a page") == 3 and len(foreign.seen[None]) == 3
    assert caplog.text.count("3 pages refused by the gateway logged this hour: the next ones are counted") == 1
    foreign.since -= reports.WINDOW  # the hour ends
    await visit(10)
    assert "7 more pages refused by the gateway in the last hour, not logged" in caplog.text
    assert "the gateway refused a page of no origin as rebound-10.example" in caplog.text


def test_a_device_names_first_the_address_it_reaches_other_networks_from(monkeypatch):
    found = (("en0", "192.168.1.5"), ("utun4", "100.101.102.103"), ("docker0", "172.17.0.1"), ("lo0", "127.0.0.1"))
    interfaces = {name: [SimpleNamespace(family=socket.AF_INET, address=address)] for name, address in found}
    monkeypatch.setattr(discovery.psutil, "net_if_addrs", lambda: interfaces)
    monkeypatch.setattr(discovery, "_outward", lambda: "192.168.1.5")
    assert discovery.addresses() == ["192.168.1.5", "100.101.102.103", "172.17.0.1"]
    monkeypatch.setattr(discovery, "_outward", lambda: None)  # no route out of this network
    assert discovery.addresses() == ["100.101.102.103", "172.17.0.1", "192.168.1.5"]


async def test_a_device_asks_a_lender_at_its_next_address_when_one_cannot_be_reached(mesh, monkeypatch):
    a, b, tiny = mesh
    await b.agent.keeper.download(tiny)
    await a.agent._mesh_round()
    monkeypatch.setattr(serving, "CONNECT", 0.2)
    a.agent.peers[b.me.device].seen = Seen(b.me.device, ("127.0.0.2", "127.0.0.1"), b.port)  # a VPN's address first
    started = time.monotonic()
    assert (await a.ask("tiny"))[:2] == (200, "Mac B")
    assert time.monotonic() - started < 5  # it gave up the first address in CONNECT seconds


@pytest.mark.parametrize(
    "door_answer",
    [
        ("send_state", lambda: web.Response(text="{", content_type="application/json")),
        ("send_catalogue", lambda: web.json_response(5)),
        ("send_manifest", lambda: web.json_response(True)),
    ],
)
async def test_a_device_whose_answer_is_of_another_shape_is_not_read_and_the_network_goes_on(
    mesh, monkeypatch, door_answer
):
    a, b, tiny = mesh
    handler, answer = door_answer

    async def answered(self, request):
        return answer()

    monkeypatch.setattr(door.Door, handler, answered)
    own = b.agent.state
    monkeypatch.setattr(b.agent, "state", lambda: {**own(), "catalogue": "0" * 16, "manifest": "0" * 16})
    await b.agent.door.reopen()
    await a.agent._mesh_round()
    assert a.agent.catalogue.get("tiny") and a.agent.manifest.admits(b.me.device)
    assert (a.agent.peers[b.me.device].misses == 1) == (handler == "send_state")


@pytest.mark.parametrize("door", ["gateway", "peer door"])
async def test_a_request_reaches_llama_server_only_under_v1(mesh, door):
    a, b, tiny = mesh
    await b.agent.keeper.download(tiny)
    await a.agent._mesh_round()
    erase = "/v1/..%2Fslots%2F0%3Faction=erase"
    if door == "gateway":
        await a.agent.keeper.download(tiny)
        async with ClientSession() as session:
            gateway = URL(f"http://127.0.0.1:{a.gateway.port}{erase}", encoded=True)
            async with session.post(gateway, json={"model": "tiny", "input": "ciao"}) as response:
                assert response.status == 404
        assert not a.servers.running
    else:
        seen = a.agent.peers[b.me.device].seen
        assert (
            await peers.call(a.agent.session, a.agent.client_ssl, seen, "POST", erase, json={"model": "tiny"}) is None
        )
        assert not b.servers.running


async def test_a_download_stops_when_the_source_sends_more_than_the_file_s_size(mesh):
    a, _, tiny = mesh
    short = replace(tiny, bytes=tiny.bytes - 1)
    with pytest.raises(ValueError, match="more than"):
        await a.files.fetch(short, a.agent.session, short.url)
    assert not a.files.partial(short).exists() and not a.files.path(short).exists()


async def test_a_device_downloads_only_once_its_share_stayed_the_same_and_stops_a_download_that_left_it(
    mesh, monkeypatch
):
    a, _, tiny = mesh
    a.agent.plan = Plan({a.me.device: ("tiny",)}, ())
    assert a.agent.wanted() is None  # a share just made: the devices may not agree yet
    a.agent.steady = agent.STEADY
    assert a.agent.wanted() == tiny
    started, stopped = asyncio.Event(), asyncio.Event()

    async def slow(model):
        started.set()
        try:
            await asyncio.sleep(60)
        finally:
            stopped.set()

    monkeypatch.setattr(a.agent.keeper, "download", slow)
    monkeypatch.setattr(agent, "POLL", 0.01)
    fetching = asyncio.create_task(a.agent.fetch())
    try:
        await asyncio.wait_for(started.wait(), 5)
        a.agent.plan = Plan({a.me.device: ()}, ())  # the plan gives the model to another device
        await asyncio.wait_for(stopped.wait(), 5)
    finally:
        fetching.cancel()


async def test_a_request_whose_llama_server_dies_before_answering_goes_to_another_copy(mesh):
    a, b, tiny = mesh
    for node in (a, b):
        await node.agent.keeper.download(tiny)
    await a.agent._mesh_round()
    real = a.servers.acquire

    async def dying(model, queue=True):
        url = await real(model, queue)
        a.servers.running[model.name].process.kill()
        await a.servers.running[model.name].process.wait()
        return url

    a.servers.acquire = dying
    status, device, _ = await a.ask("tiny")
    assert (status, device) == (200, "Mac B")


async def test_a_gateway_failure_reaches_the_app_as_json(mesh, monkeypatch):
    a, _, _ = mesh

    async def broken(request):
        raise RuntimeError("something unexpected")

    monkeypatch.setattr(a.agent.serving, "_request", broken)
    status, _, body = await a.ask("tiny")
    assert status == 500 and body["error"]["type"] == "internal_error"


async def test_a_model_larger_than_the_memory_a_device_gives_models_is_not_ready_there_and_not_waited_for(mesh):
    a, _, tiny = mesh
    await a.agent.keeper.download(tiny)
    assert "tiny" in a.agent.ready()
    a.servers.budget = tiny.memory - 1  # max_memory_gb lowered after the download
    assert "tiny" not in a.agent.ready()
    started = time.monotonic()
    async with ClientSession() as session:
        url = f"http://127.0.0.1:{a.gateway.port}/v1/embeddings"
        async with session.post(url, json={"model": "tiny", "input": "ciao"}) as response:
            assert response.status == 503 and "Retry-After" not in response.headers
    assert time.monotonic() - started < 5


async def test_a_lender_that_could_not_be_reached_is_asked_after_the_others_for_a_while(trio):
    a, first, second, tiny = trio
    serving_ = a.agent.serving
    assert serving_._lenders(tiny)[0] is a.agent.peers[first.me.device]
    serving_.shunned[first.me.device] = time.monotonic()
    assert [peer.seen.device for peer in serving_._lenders(tiny)] == [second.me.device, first.me.device]
    serving_.shunned[first.me.device] = time.monotonic() - serving.SHUNNED
    assert serving_._lenders(tiny)[0] is a.agent.peers[first.me.device]


async def test_a_device_downloads_a_model_from_a_device_of_the_network_that_holds_it_before_the_hub(mesh, fake_hub):
    a, b, tiny = mesh
    await b.agent.keeper.download(tiny)
    assert fake_hub == [tiny.file]
    await a.agent._mesh_round()
    await a.agent.keeper.download(tiny)
    assert a.files.complete(tiny) and fake_hub == [tiny.file]  # from Mac B, not the hub
    b.agent.settings = replace(b.agent.settings, lend="never")  # a device that does not lend gives no file
    await a.agent._mesh_round()
    assert a.agent.keeper.holders(tiny.weights) == ()


async def test_a_wrong_file_stops_the_download_without_contacting_the_hub(mesh, fake_hub, caplog):
    a, b, tiny = mesh
    await b.agent.keeper.download(tiny)
    b.files.path(tiny.weights).write_bytes(b"x" * tiny.bytes)  # its copy went bad on its disk
    await a.agent._mesh_round()
    await a.agent.keeper.download(tiny)
    assert not a.files.complete(tiny) and fake_hub == [tiny.file]
    assert "sha256" in caplog.text and "gramscii-network download tiny" in caplog.text
    assert a.agent.state()["stalled"] == ["tiny"]
    a.agent.steady = agent.STEADY
    assert a.agent.wanted() is None
    await a.files.fetch(tiny.weights, a.agent.session, tiny.url)
    assert a.agent.state()["stalled"] == [] and a.files.complete(tiny)


async def test_a_device_stops_lending_above_70_percent_and_lends_again_only_below_50(tmp_path, monkeypatch):
    node = await Node(created(tmp_path / "a", "home"), "Mac A", lend="when-free").start()
    try:
        monkeypatch.setattr(hardware, "gpu_use", lambda accelerator, own: (None, 0))
        for load, lends in ((60, True), (75, False), (60, False), (45, True), (65, True)):
            monkeypatch.setattr(psutil, "cpu_percent", lambda interval=None, load=load: float(load))
            await node.agent.measure()
            assert node.agent.lending() is lends, load
    finally:
        await node.close()


async def test_the_files_of_removed_models_count_as_room_on_the_disk(mesh):
    a, _, tiny = mesh
    await a.agent.keeper.download(tiny)
    before = a.agent.device().disk
    a.agent.catalogue = a.agent.catalogue.remove("tiny")
    assert a.agent.device().disk == before  # the file is still there, and it goes first when the disk is needed


async def test_a_revocation_without_a_server_that_stopped_halfway_is_finished(tmp_path, monkeypatch):
    first = created(tmp_path / "a", "home")
    b_me = paired(tmp_path / "b", first, None)
    c_me = paired(tmp_path / "c", first, None)
    a, b = await Node(first, "Mac A").start(), await Node(b_me, "Mac B").start()
    try:
        seen = {b_me.device: Seen(b_me.device, ("127.0.0.1",), b.port)}
        real = manifest.install

        def cut(me, package):  # the power goes on Mac A once Mac B has the new key, before Mac A installs it
            if me.device == first.device:
                raise OSError("power cut")
            return real(me, package)

        monkeypatch.setattr(manifest, "install", cut)
        async with ClientSession() as session:
            with pytest.raises(OSError):
                await peers.rekey(first, session, {c_me.device}, [b_me.device], seen)
            assert peers.interrupted(first)
            assert oct((first.root / peers.PENDING).stat().st_mode & 0o777) == "0o600"
            monkeypatch.setattr(manifest, "install", real)
            assert await peers.hand_over(first, session, seen) == ([], [])  # Mac B took it before the cut
        assert not peers.interrupted(first)
        held = manifest.load(first.root)
        assert held.admits(b_me.device) and not held.admits(c_me.device)
        assert (first.root / "network.pem").read_bytes() == (b_me.root / "network.pem").read_bytes()
    finally:
        await a.close()
        await b.close()


async def test_a_model_every_device_starts_keeping_at_once_leaves_the_hub_once(mesh, fake_hub):
    a, b, tiny = mesh
    for node in (a, b, a):  # each hears the other, and both plan alike
        await node.agent._mesh_round()
    seed = a.agent.plan.seeds["tiny"]
    assert b.agent.plan.seeds["tiny"] == seed and tiny.name in a.agent.share() and tiny.name in b.agent.share()
    first, then = (a, b) if a.me.device == seed else (b, a)
    for node in (a, b):
        node.agent.steady = agent.STEADY
    assert then.agent.wanted() is None  # it waits for the seed rather than fetching the file from the hub too
    assert first.agent.wanted() == tiny
    await first.agent.keeper.download(tiny)
    await then.agent._mesh_round()
    assert then.agent.wanted() == tiny
    await then.agent.keeper.download(tiny)
    assert then.files.complete(tiny) and fake_hub == [tiny.file]  # once, from the hub; then from the seed


async def test_only_a_new_plan_can_assign_an_absent_file_to_another_seed(mesh, fake_hub):
    a, b, tiny = mesh
    for node in (a, b, a):
        await node.agent._mesh_round()
    first, then = (a, b) if a.me.device == a.agent.plan.seeds["tiny"] else (b, a)
    then.agent.steady = agent.STEADY
    first.agent.keeper.failed["tiny"] = tiny
    await then.agent._mesh_round()
    assert then.agent.wanted() is None
    await then.agent.keeper.download(tiny)
    assert fake_hub == []
    first.agent.keeper = keeping.Keeper(first.agent)
    await first.agent.keeper.download(tiny)
    (first.me.root / "sharing.paused").touch()
    await then.agent._mesh_round()
    assert then.agent.wanted() is None
    first.agent.settings = replace(first.agent.settings, lend="never")
    await then.agent._mesh_round()
    assert then.agent.plan.seeds["tiny"] == then.me.device and then.agent.wanted() == tiny


async def test_a_device_says_what_it_downloads_and_how_far_it_got(mesh, fake_hub):
    a, b, tiny = mesh
    a.agent.keeper.current = tiny
    a.files.partial(tiny.weights).write_bytes(b"x" * 100)
    await b.agent._mesh_round()
    state = next(peer.state for peer in b.agent.peers.values())
    assert state["fetching"] == {"tiny": 100} and state["stalled"] == []
    with pytest.raises(ValueError, match="downloads"):
        peers.checked({**state, "fetching": {"tiny": -1}})


async def test_a_streamed_answer_cut_off_midway_ends_with_an_error_the_app_sees(mesh):
    a, _, tiny = mesh
    await a.agent.keeper.download(tiny)
    async with ClientSession() as session:
        body = {"model": "tiny", "stream": True, "messages": [{"role": "user", "content": "whole"}]}
        url = f"http://127.0.0.1:{a.gateway.port}/v1/chat/completions"
        async with session.post(url, json=body) as response:
            whole = await response.text()
        body["messages"][0]["content"] = "die midway"
        async with session.post(url, json=body) as response:
            cut = await response.text()
    assert whole.endswith("data: [DONE]\n\n") and "error" not in whole
    assert '"half"' in cut and cut.endswith(serving.CUT.decode())
    assert "[DONE]" not in cut


async def test_a_device_whose_network_got_a_new_key_without_it_says_so(mesh, monkeypatch):
    a, b, _ = mesh
    a.agent.elsewhere("someone else")  # a device of another network: nothing to say
    assert a.agent.left_out_since is None
    a.agent.elsewhere(b.me.device)  # Mac B, of this network, announces another key
    assert not a.agent.left_out()  # not yet: the new key may be on its way
    a.agent.left_out_since -= agent.LEFT_OUT
    assert a.agent.left_out()
    async with ClientSession() as session:
        async with session.get(f"http://127.0.0.1:{a.gateway.port}/network") as response:
            assert (await response.json())["left_out"] is True


async def test_a_revoked_device_is_not_listed_as_unreachable(mesh):
    a, b, _ = mesh
    url = f"http://127.0.0.1:{a.gateway.port}/network"
    async with ClientSession() as session:
        a.agent.peers[b.me.device].state = None  # it stopped answering
        async with session.get(url) as response:
            assert (await response.json())["unreachable"] == [b.me.device]
        manifest.revoke(a.me, b.me.device)
        a.agent.reread_manifest()
        async with session.get(url) as response:
            assert (await response.json())["unreachable"] == []  # left out on purpose, not lost


async def test_a_guest_uses_and_lends_models_without_the_network_s_key_and_keeps_its_place_through_a_new_key(
    tmp_path, fake_hub
):
    tiny = await tiny_model("tiny", "tiny-Q4_K_M.gguf")
    first = created(tmp_path / "a", "home")
    guest = paired(tmp_path / "g", first, None, "Guest", guest=True)
    gone = paired(tmp_path / "c", first, None)
    assert not guest.invites and guest.role == "mesh" and not (guest.root / "network.key").exists()
    assert manifest.load(first.root).get(guest.device).kind == "guest"
    for me in (first, guest):
        catalogue.save(me.root, catalogue.Catalogue(()).put(tiny))
    a, g = await Node(first, "Mac A").start(), await Node(guest, "Guest").start()
    try:
        a.agent.seen(guest.device, Seen(guest.device, ("127.0.0.1",), g.port))
        g.agent.seen(first.device, Seen(first.device, ("127.0.0.1",), a.port))
        await g.agent.keeper.download(tiny)
        await a.agent._mesh_round()
        status, device, _ = await a.ask("tiny")
        assert status == 200 and device == "Guest"  # the guest lends like any computer
        seen = {guest.device: Seen(guest.device, ("127.0.0.1",), g.port)}
        async with ClientSession() as session:
            took, _ = await peers.rekey(first, session, {gone.device}, [guest.device], seen)
        assert took == [guest.device]
        assert (guest.root / "network.pem").read_bytes() == (first.root / "network.pem").read_bytes()
        assert not (guest.root / "network.key").exists()  # a new certificate, and still no key
        await g.agent.rekeyed()
        await a.agent.rekeyed()
        await a.agent._mesh_round()
        status, device, _ = await a.ask("tiny")
        assert status == 200 and device == "Guest"
    finally:
        await a.close()
        await g.close()


async def test_a_device_sends_its_requests_only_to_the_devices_its_settings_name(mesh, fake_hub):
    a, b, tiny = mesh
    await b.agent.keeper.download(tiny)
    await a.agent._mesh_round()
    a.agent.settings = replace(a.agent.settings, ask_only=("Mac C",))
    status, _, answer = await a.ask("tiny")
    assert status == 404 or status == 503, answer  # Mac B holds it, but this device does not send it there
    a.agent.settings = replace(a.agent.settings, ask_only=(b.me.device,))  # by id: both are named Mac in the manifest
    status, device, _ = await a.ask("tiny")
    assert status == 200 and device == "Mac B"


async def test_devices_that_share_a_name_are_told_apart_by_their_ids(mesh):
    a, b, _ = mesh
    await a.agent._mesh_round()
    assert a.agent.serving._names() == {a.me.device: "Mac A", b.me.device: "Mac B"}
    a.agent.machine = replace(a.agent.machine, name="Mac B")  # two computers of the same model, named alike
    named = a.agent.serving._names()
    assert named == {a.me.device: f"Mac B [{a.me.device[:6]}]", b.me.device: f"Mac B [{b.me.device[:6]}]"}


async def test_what_a_device_says_of_itself_never_widens_where_requests_go(mesh, fake_hub):
    a, b, tiny = mesh
    for node in (a, b):
        await node.agent.keeper.download(tiny)
    await a.agent._mesh_round()
    a.agent.settings = replace(a.agent.settings, ask_only=("Mac Studio",))
    a.agent.peers[b.me.device].state["name"] = "Mac Studio"  # Mac B calls itself what this device trusts
    assert a.agent.serving._lenders(tiny) == []  # the manifest names it Mac, whatever it says
    a.agent.settings = replace(a.agent.settings, ask_only=())
    a.agent.peers[b.me.device].state.update(speed=10**9, rates={"tiny": 10**6})  # it says it is very fast
    assert a.agent.serving._holders(tiny, True, None)[0][0] == a.me.device  # this device still answers first


async def test_announcements_alone_do_not_tell_a_device_it_was_left_out(mesh):
    a, b, _ = mesh
    await a.agent._mesh_round()
    a.agent.elsewhere(b.me.device)  # anyone on the local network may announce Mac B under another key
    a.agent.left_out_since -= agent.LEFT_OUT
    assert not a.agent.left_out() and a.agent.left_out_since is None  # Mac B still answers over TLS


async def test_a_guest_s_copy_of_the_catalogue_is_not_taken(tmp_path, fake_hub):
    tiny = await tiny_model("tiny", "tiny-Q4_K_M.gguf")
    first = created(tmp_path / "a", "home")
    guest = paired(tmp_path / "g", first, None, "Guest", guest=True)
    catalogue.save(guest.root, catalogue.Catalogue(()).put(tiny))  # the guest adds a model by hand
    a, g = await Node(first, "Mac A").start(), await Node(guest, "Guest").start()
    try:
        a.agent.seen(guest.device, Seen(guest.device, ("127.0.0.1",), g.port))
        await a.agent._mesh_round()
        assert a.agent.catalogue.get("tiny") is None and a.agent.peers[guest.device].state is not None
    finally:
        await a.close()
        await g.close()


async def test_a_computer_that_knocks_is_told_to_the_owner_once_and_only_where_it_can_be_let_in(tmp_path, fake_hub):
    tiny = await tiny_model("tiny", "tiny-Q4_K_M.gguf")
    first = created(tmp_path / "a", "home")
    guest = paired(tmp_path / "g", first, None, "Guest", guest=True)
    for me in (first, guest):
        catalogue.save(me.root, catalogue.Catalogue(()).put(tiny))
    a, g = await Node(first, "Mac A").start(), await Node(guest, "Guest").start()
    told = {node: [] for node in (a, g)}
    for node in (a, g):
        node.agent.notifier.notify = told[node].append
    try:
        for node in (a, g):
            node.agent.knocked("k1", "Mac di Luca")
            node.agent.knocked("k1", "Mac di Luca")  # announced again
        assert len(told[a]) == 1 and "Mac di Luca" in told[a][0] and told[g] == []
        assert (await a.network())["knocking"] == ["Mac di Luca"]
        assert (await g.network())["knocking"] == []  # a guest cannot let it in
        a.agent.knocked("k1", None)
        assert (await a.network())["knocking"] == []
    finally:
        await a.close()
        await g.close()


async def test_a_complete_partial_file_is_checked_against_the_selected_source_without_switching_sources(tmp_path):
    owner = created(tmp_path / "home", "home")
    peer = paired(tmp_path / "peer", owner, None)
    held = Seen(peer.device, ("127.0.0.1", "127.0.0.2"), identity.settings(peer.root).peer_port)
    content = WEIGHTS["tiny-Q4_K_M.gguf"]
    weights = catalogue.Weights(
        f"{catalogue.HUB}/example/tiny-GGUF/resolve/{'a' * 40}/tiny.gguf",
        hashlib.sha256(content).hexdigest(),
        len(content),
        0,
    )
    files = Files(owner.root / "models")
    places = keeping.sources(owner, weights, owner.context(server=False), held)
    assert len(places) == 2 and all(
        options["server_hostname"] == identity.hostname(peer.device) for _, options in places
    )
    assert all(url != weights.url for url, _ in places)
    async with ClientSession() as session:
        files.partial(weights).write_bytes(b"x" * weights.bytes)
        with pytest.raises(ValueError, match="sha256"):
            await keeping.fetch(files, weights, session, places)
        assert not files.ready(weights) and not files.partial(weights).exists()
        files.partial(weights).write_bytes(content)
        await keeping.fetch(files, weights, session, places)
        assert files.ready(weights)
