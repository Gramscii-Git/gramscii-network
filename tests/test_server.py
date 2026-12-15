"""A network with a server: the real server agent and two members on loopback."""

import time
from dataclasses import replace

import pytest
from aiohttp import ClientSession
from conftest import Node, created, paired, tiny_model

from gramscii_network import backend, catalogue, cli, hub, identity, manifest, peers, reports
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
    await a.agent.keeper.download(tiny)
    assert not a.files.ready(tiny) and a.agent.keeper.waiting["tiny"]  # the server answered "still fetching"
    for task in list(server.agent.background):
        await task
    assert server.files.ready(tiny)
    for member in (a, b):
        member.agent.keeper.waiting.clear()
        await member.agent.keeper.download(tiny)
        assert member.files.ready(tiny)
    assert fake_hub == [tiny.file]


async def test_a_member_downloads_a_draft_model_from_the_server_as_it_downloads_a_model(office, fake_hub):
    server, (a, b), tiny = office
    async with ClientSession() as session:
        draft, _ = await hub.weights(session, "example/tiny-GGUF", "small-Q8_0.gguf")
    drafted = replace(tiny, flags=("--spec-type", "draft-simple"), changed=catalogue.now(), draft=draft)
    server.agent.catalogue = server.agent.catalogue.put(drafted)
    await _round(server, [a, b])
    assert a.agent.catalogue.get("tiny") == drafted
    await a.agent.keeper.download(drafted)  # the server answers "still fetching", and fetches both files
    for task in list(server.agent.background):
        await task
    a.agent.keeper.waiting.clear()
    await a.agent.keeper.download(drafted)
    assert server.files.complete(drafted) and a.files.complete(drafted)
    assert sorted(fake_hub) == sorted([tiny.file, draft.file])


async def test_requests_go_from_member_to_member(office):
    server, (a, b), tiny = office
    await _round(server, [a, b])
    for task in [server.agent.keeper.mirror(tiny)]:
        await task
    await b.agent.keeper.download(tiny)
    await _round(server, [a, b])
    status, device, body = await a.ask("tiny")
    assert (status, device) == (200, "Mac B") and body["weights"] == f"{tiny.sha256}.gguf"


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


async def test_a_member_registers_only_as_the_device_its_certificate_names(office, caplog):
    server, (a, b), _ = office
    await _round(server, [a, b])
    impostor = {"state": {**a.agent.state(), "device": b.me.device}, "port": a.port}
    async with ClientSession() as session:
        for _ in range(2):
            async with session.post(
                f"https://127.0.0.1:{server.port}/register",
                json=impostor,
                ssl=a.me.context(server=False),
                server_hostname=identity.hostname(server.me.device),
            ) as response:
                assert response.status == 403
    assert server.agent.peers[b.me.device].seen.port == b.port
    assert caplog.text.count(f"device {a.me.device} registered as {b.me.device}") == 1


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


async def test_a_member_whose_state_is_malformed_is_refused_and_the_server_goes_on(office, monkeypatch, caplog):
    server, (a, b), _ = office
    await _round(server, [a, b])
    whole = b.agent.state
    monkeypatch.setattr(b.agent, "state", lambda: {**whole(), "accelerator": "tpu"})
    for _ in range(2):
        await b.agent._member_round()
    server.agent._server_round()  # the plan is made again: the refused state is not in it
    assert server.agent.peers[b.me.device].state["accelerator"] == whole()["accelerator"]
    assert caplog.text.count(f"the registration of {b.me.device} is refused") == 1


async def test_a_member_spends_only_its_own_share_of_the_server_s_log(office, monkeypatch, caplog):
    server, (a, b), _ = office
    await _round(server, [a, b])
    monkeypatch.setattr(reports, "LIMIT", 1)
    whole_a, whole_b = a.agent.state, b.agent.state
    for wrong in ({"accelerator": "tpu"}, {"memory": "a lot"}):  # Mac A spends its share
        monkeypatch.setattr(a.agent, "state", lambda wrong=wrong: {**whole_a(), **wrong})
        await a.agent._member_round()
    monkeypatch.setattr(b.agent, "state", lambda: {**whole_b(), "accelerator": "tpu"})
    await b.agent._member_round()
    assert f"the registration of {b.me.device} is refused" in caplog.text
    impostor = {"state": {**whole_a(), "device": b.me.device}, "port": a.port}
    async with ClientSession() as session:
        async with session.post(
            f"https://127.0.0.1:{server.port}/register",
            json=impostor,
            ssl=a.me.context(server=False),
            server_hostname=identity.hostname(server.me.device),
        ) as response:
            assert response.status == 403
    assert f"device {a.me.device} registered as {b.me.device}" in caplog.text


async def test_a_member_believes_no_device_of_another_protocol_in_the_server_s_view(office, monkeypatch):
    server, (a, b), _ = office
    await _round(server, [a, b])
    whole = server.agent.view

    def mixed() -> dict:
        """The view, with Mac B as a device of another protocol would give itself."""
        view = whole()
        devices = [
            {**entry, "state": {**entry["state"], "protocol": 0}} if entry["state"]["device"] == b.me.device else entry
            for entry in view["devices"]
        ]
        return {**view, "devices": devices}

    assert b.me.device in a.agent.peers
    monkeypatch.setattr(server.agent, "view", mixed)
    await a.agent._member_round()
    assert set(a.agent.peers) == {server.me.device}


@pytest.mark.parametrize(
    "wrong", [{"addresses": None}, {"port": "8470"}, {"catalogue": None}, {"plan": {"a": [1]}}, {"homeless": [None]}]
)
async def test_a_member_reads_nothing_of_a_server_s_view_of_another_shape(office, monkeypatch, caplog, wrong):
    server, (a, b), _ = office
    await _round(server, [a, b])
    before = dict(a.agent.peers)
    whole = server.agent.view

    def broken() -> dict:
        view = whole()
        if set(wrong) & {"catalogue", "plan", "homeless"}:
            return {**view, **wrong}
        return {**view, "devices": [{**entry, **wrong} for entry in view["devices"]]}

    monkeypatch.setattr(server.agent, "view", broken)
    await a.agent._member_round()
    assert a.agent.peers == before and "the server's view is not read" in caplog.text


async def test_a_member_downloads_through_the_address_of_the_server_it_reaches(office, monkeypatch):
    server, (a, b), tiny = office
    await _round(server, [a, b])
    monkeypatch.setattr(backend, "CONNECT", 0.2)
    a.me.server["addresses"] = ["127.0.0.2", "127.0.0.1"]  # first a container bridge's, out of the members' reach
    a.agent.seen(server.me.device, Seen(server.me.device, (), server.port))  # an announcement that names no address
    assert a.me.server["addresses"] == ["127.0.0.2", "127.0.0.1"]
    started = time.monotonic()
    await a.agent.keeper.download(tiny)
    assert time.monotonic() - started < 5  # it gave up the first address in CONNECT seconds
    for task in list(server.agent.background):
        await task
    a.agent.keeper.waiting.clear()
    await a.agent.keeper.download(tiny)
    assert a.files.ready(tiny)


async def test_the_server_waits_before_fetching_again_a_file_it_could_not_fetch(office, fake_hub):
    server, (a, b), tiny = office
    await _round(server, [a, b])
    server.agent.keeper.waiting["tiny"] = time.monotonic() + 600  # its last fetch failed
    await a.agent.keeper.download(tiny)
    assert not server.agent.background and fake_hub == []


async def test_members_still_reach_each_other_while_the_server_does_not_answer(office):
    server, (a, b), tiny = office
    await _round(server, (a, b))
    assert a.agent.peers[b.me.device].state is not None
    await server.agent.door.close()  # the server goes away
    for _ in range(4):
        await a.agent._member_round()
    assert a.agent.peers[b.me.device].state is not None and a.agent.peers[b.me.device].misses == 0


async def test_a_member_keeps_the_server_s_new_address_for_its_next_start(office):
    _, (a, _), _ = office
    server_device = a.me.server["device"]
    a.agent.seen(server_device, Seen(server_device, ("10.0.0.7",), 8470))
    assert identity.load(a.me.root).server["addresses"] == ["10.0.0.7"]
