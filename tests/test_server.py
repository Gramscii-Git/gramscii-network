"""A network with a server: the real server agent and two members on loopback."""

import pytest
from aiohttp import ClientSession
from conftest import Node, created, joined_before_manifests, paired, signed_long_ago, tiny_model

from gramscii_network import catalogue, cli, identity, manifest, peers
from gramscii_network.discovery import Seen


@pytest.fixture
async def office(tmp_path, fake_hub, monkeypatch):
    tiny = await tiny_model("tiny", "tiny-Q4_K_M.gguf")
    server_identity = created(tmp_path / "s", "office", server=True)
    catalogue.save(server_identity.root, catalogue.Catalogue(()).put(tiny))
    server = await Node(server_identity, "Server", lend="never").start()
    address = {"device": server_identity.device, "addresses": ["127.0.0.1"], "port": server.port}
    members = []
    for name in ("Mac A", "Mac B"):
        me = paired(tmp_path / name.replace(" ", ""), server_identity, dict(address))
        members.append(await Node(me, name).start())
    yield server, members, tiny
    for node in (server, *members):
        await node.close()


async def _round(server, members):
    """Rounds enough for every member to hear of the others: a member's view is the one of its last registration."""
    for _ in range(3):
        for member in members:
            await member.agent._member_round()
        server.agent._server_round()


async def test_members_get_the_catalogue_and_the_plan_from_the_server(office):
    server, (a, b), tiny = office
    assert a.agent.catalogue.models == ()
    await _round(server, [a, b])
    assert a.agent.catalogue.digest == b.agent.catalogue.digest == server.agent.catalogue.digest
    assert a.agent.plan == b.agent.plan == server.agent.plan
    # The server never lends: a member is the model's home, whatever copy the server keeps for itself.
    assert any("tiny" in server.agent.plan.holds[member.me.device] for member in (a, b))


async def test_a_member_downloads_from_the_server_which_fetches_each_file_from_the_hub_once(office, fake_hub):
    server, (a, b), tiny = office
    await _round(server, [a, b])
    await a.agent.download(tiny)
    assert not a.files.ready(tiny) and a.agent.waiting["tiny"]  # the server answered "still fetching"
    for task in list(server.agent.background):
        await task
    assert server.files.ready(tiny)
    for member in (a, b):
        member.agent.waiting.clear()
        await member.agent.download(tiny)
        assert member.files.ready(tiny)
    assert fake_hub == [tiny.file]


async def test_requests_go_from_member_to_member(office):
    server, (a, b), tiny = office
    await _round(server, [a, b])
    for task in [server.agent.mirror(tiny)]:
        await task
    await b.agent.download(tiny)
    await _round(server, [a, b])
    status, device, body = await a.ask("tiny")
    assert (status, device) == (200, "Mac B") and body["weights"] == tiny.file


async def test_a_member_that_stops_registering_keeps_its_place_for_a_while_then_leaves_the_plan(office, monkeypatch):
    server, (a, b), _ = office
    await _round(server, [a, b])
    assert b.me.device in server.agent.plan.holds
    monkeypatch.setattr("gramscii_network.agent.MISSES", 0)
    server.agent._server_round()
    assert server.agent.plan.holds.keys() == {server.me.device, a.me.device, b.me.device}  # asleep for a moment
    assert server.agent.peers == {}  # and asked nothing meanwhile
    monkeypatch.setattr("gramscii_network.agent.AWAY", 0)
    server.agent._server_round()
    assert server.agent.plan.holds.keys() == {server.me.device}


async def test_the_catalogue_is_changed_only_on_the_server(office, monkeypatch):
    _, (a, _), _ = office
    monkeypatch.setattr(identity, "home", lambda: a.me.root)
    with pytest.raises(SystemExit, match="change its catalogue on the server"):
        cli.remove(type("Args", (), {"name": "tiny"})())
    assert not a.me.invites


async def test_a_member_registers_only_as_the_device_its_certificate_names(office):
    server, (a, b), _ = office
    await _round(server, [a, b])
    impostor = {"state": {**a.agent.state(), "device": b.me.device}, "port": a.port}
    async with ClientSession() as session:
        async with session.post(
            f"https://127.0.0.1:{server.port}/register",
            json=impostor,
            ssl=a.me.context(server=False),
            server_hostname=identity.hostname(server.me.device),
        ) as response:
            assert response.status == 403
    assert server.agent.peers[b.me.device].seen.port == b.port


async def test_a_revoked_member_is_refused_by_the_server_and_by_the_other_members(office):
    server, (a, b), _ = office
    await _round(server, [a, b])
    manifest.revoke(server.me, b.me.device)
    await server.agent._refresh()
    await _round(server, [a, b])
    assert b.me.device not in server.agent.peers and b.me.device not in a.agent.peers
    assert b.me.device not in server.agent.plan.holds
    registration = {"state": b.agent.state(), "port": b.port}
    at_server = Seen(server.me.device, ("127.0.0.1",), server.port)
    at_a = Seen(a.me.device, ("127.0.0.1",), a.port)
    assert (
        await peers.call(b.agent.session, b.agent.client_ssl, at_server, "POST", "/register", json=registration) is None
    )
    assert await peers.call(b.agent.session, b.agent.client_ssl, at_a, "GET", "/state") is None


async def test_a_network_with_a_server_made_before_manifests_declares_each_member_when_it_registers(
    tmp_path, monkeypatch
):
    with signed_long_ago(monkeypatch):
        server_identity = identity.create(tmp_path / "s", "office", server=True)
    manifest.settle(server_identity, "Server")
    server = await Node(server_identity, "Server", lend="never").start()
    address = {"device": server_identity.device, "addresses": ["127.0.0.1"], "port": server.port}
    members = []
    try:
        for name in ("Mac A", "Mac B"):
            with signed_long_ago(monkeypatch):
                me = joined_before_manifests(tmp_path / name.replace(" ", ""), server_identity, dict(address))
            assert not manifest.settle(me, name).entries  # a member waits for the server to declare it
            members.append(await Node(me, name).start())
        a, b = members
        await _round(server, members)
        for node in (server, a, b):
            held = manifest.load(node.me.root)
            assert {entry.device for entry in held.admitted} == {server.me.device, a.me.device, b.me.device}
        assert manifest.load(server.me.root).get(a.me.device).name == "Mac A"
        assert a.agent.peers[b.me.device].state["name"] == "Mac B"
    finally:
        for node in (server, *members):
            await node.close()
