"""A network without a server: real agents on loopback, TLS between them, the stand-in llama-server."""

import ssl

import pytest
from aiohttp import ClientConnectorError, ClientOSError, ClientSession, ServerDisconnectedError
from conftest import Node, created, joined_before_manifests, paired, signed_long_ago, tiny_model

from gramscii_network import catalogue, identity, manifest, peers
from gramscii_network.discovery import Seen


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
    await b.agent.download(tiny)
    assert fake_hub == [tiny.file] and b.files.ready(tiny)
    await a.agent._mesh_round()
    status, device, body = await a.ask("tiny")
    assert (status, device) == (200, "Mac B")
    assert body == {"weights": tiny.file, "path": "/v1/embeddings", "input": "ciao"}
    assert list(b.servers.running) == ["tiny"] and b.servers.active == 0


async def test_a_device_with_the_model_answers_itself(mesh):
    a, b, tiny = mesh
    await a.agent.download(tiny)
    await b.agent.download(tiny)
    await a.agent._mesh_round()
    assert (await a.ask("tiny"))[:2] == (200, "Mac A")


async def test_a_device_that_does_not_lend_is_not_asked(tmp_path, fake_hub):
    tiny = await tiny_model("tiny", "tiny-Q4_K_M.gguf")
    first = created(tmp_path / "a", "home")
    second = paired(tmp_path / "b", first, None)
    for me in (first, second):
        catalogue.save(me.root, catalogue.Catalogue(()).put(tiny))
    a, b = await Node(first, "Mac A").start(), await Node(second, "Mac B", lend="never").start()
    try:
        a.agent.seen(second.device, Seen(second.device, ("127.0.0.1",), b.port))
        await b.agent.download(tiny)
        await a.agent._mesh_round()
        status, _, body = await a.ask("tiny")
        assert status == 503 and "no free device" in body["error"]["message"]
        assert b.servers.running == {}
    finally:
        await a.close()
        await b.close()


async def test_a_model_outside_the_catalogue_is_refused(mesh):
    a, _, _ = mesh
    status, _, body = await a.ask("somebody-elses-model")
    assert status == 404 and body["error"]["type"] == "model_not_found"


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


async def test_a_device_the_manifest_does_not_declare_is_neither_asked_nor_answered(mesh, tmp_path):
    a, b, _ = mesh
    # Made with the network's own key, so its certificate is genuine, but never paired: the manifest lacks it.
    key, public = identity.device_key()
    undeclared = identity.join(tmp_path / "u", a.me.bundle(public, None, "computer"), key)
    async with ClientSession() as session:
        async with session.get(
            f"https://127.0.0.1:{b.port}/state",
            ssl=undeclared.context(server=False),
            server_hostname=identity.hostname(b.me.device),
        ) as response:
            assert response.status == 403
    (tmp_path / "u" / "manifest.json").write_text((a.me.root / "manifest.json").read_text())
    intruder = await Node(undeclared, "Intruder").start()
    try:
        a.agent.seen(undeclared.device, Seen(undeclared.device, ("127.0.0.1",), intruder.port))
        await a.agent._mesh_round()
        assert a.agent.peers[undeclared.device].state is None
        assert undeclared.device not in a.agent.plan.holds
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
            assert await peers.rekey(a.me, session, {c.me.device}, answered, seen) == [b.me.device]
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


async def test_a_network_made_before_manifests_declares_its_devices_without_pairing_again(tmp_path, monkeypatch):
    with signed_long_ago(monkeypatch):
        first = identity.create(tmp_path / "a", "home", server=False)
        second = joined_before_manifests(tmp_path / "b", first, None)
    assert manifest.load(first.root).entries == () == manifest.load(second.root).entries
    for me, name in ((first, "Mac A"), (second, "Mac B")):
        manifest.settle(me, name)  # what `start` does first
    a, b = await Node(first, "Mac A").start(), await Node(second, "Mac B").start()
    try:
        a.agent.seen(second.device, Seen(second.device, ("127.0.0.1",), b.port))
        b.agent.seen(first.device, Seen(first.device, ("127.0.0.1",), a.port))
        for _ in range(2):
            await a.agent._mesh_round()
            await b.agent._mesh_round()
        for node in (a, b):
            held = manifest.load(node.me.root)
            assert {(entry.device, entry.name) for entry in held.admitted} == {
                (first.device, "Mac A"),
                (second.device, "Mac B"),
            }
        assert a.agent.peers[second.device].state and b.agent.peers[first.device].state
        # A certificate the network's key signs after the manifest exists, and never declared, stays refused.
        late = joined_before_manifests(tmp_path / "late", first, None)
        async with ClientSession() as session:
            async with session.get(
                f"https://127.0.0.1:{b.port}/state",
                ssl=late.context(server=False),
                server_hostname=identity.hostname(second.device),
            ) as response:
                assert response.status == 403
    finally:
        await a.close()
        await b.close()
