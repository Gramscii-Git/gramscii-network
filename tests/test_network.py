"""A network without a server: two real agents on loopback, TLS between them, the stand-in llama-server."""

import ssl

import pytest
from aiohttp import ClientConnectorError, ClientOSError, ClientSession, ServerDisconnectedError
from conftest import Node, paired, tiny_model

from gramscii_network import catalogue, identity
from gramscii_network.discovery import Seen


@pytest.fixture
async def mesh(tmp_path, fake_hub):
    tiny = await tiny_model("tiny", "tiny-Q4_K_M.gguf")
    first = identity.create(tmp_path / "a", "home", server=False)
    second = paired(tmp_path / "b", first, None)
    for me in (first, second):
        catalogue.save(me.root, catalogue.Catalogue(()).put(tiny))
    a, b = await Node(first, "Mac A").start(), await Node(second, "Mac B").start()
    a.agent.seen(second.device, Seen(second.device, ("127.0.0.1",), b.door.port))
    b.agent.seen(first.device, Seen(first.device, ("127.0.0.1",), a.door.port))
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
    first = identity.create(tmp_path / "a", "home", server=False)
    second = paired(tmp_path / "b", first, None)
    for me in (first, second):
        catalogue.save(me.root, catalogue.Catalogue(()).put(tiny))
    a, b = await Node(first, "Mac A").start(), await Node(second, "Mac B", lend="never").start()
    try:
        a.agent.seen(second.device, Seen(second.device, ("127.0.0.1",), b.door.port))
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
    a.agent._reread()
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
                f"https://127.0.0.1:{b.door.port}/state",
                ssl=stranger.context(server=False),
                server_hostname=identity.hostname(b.me.device),
            )


async def test_a_device_is_checked_against_the_id_it_announced(mesh):
    a, b, _ = mesh
    async with ClientSession() as session:
        with pytest.raises(ClientConnectorError) as raised:
            await session.get(
                f"https://127.0.0.1:{b.door.port}/state",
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
                async with session.get(f"https://127.0.0.1:{b.door.port}/state", ssl=context) as response:
                    await response.read()


async def test_a_device_that_speaks_for_another_is_not_believed(mesh, monkeypatch):
    a, b, _ = mesh
    monkeypatch.setattr(b.agent, "state", lambda: {**type(b.agent).state(b.agent), "device": "someone-else"})
    await a.agent._mesh_round()
    assert a.agent.peers[b.me.device].state is None
    assert set(a.agent.plan.holds) <= {a.me.device}
