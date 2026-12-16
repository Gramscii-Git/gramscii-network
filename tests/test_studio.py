"""The local window, admission decisions, placement and sharing against a running gateway."""

import asyncio
import secrets

import pytest
from aiohttp import ClientSession, WSServerHandshakeError
from aiohttp.test_utils import TestServer
from conftest import Node, created, paired, tiny_model

from gramscii_network import catalogue, identity, manifest
from gramscii_network.studio import application
from gramscii_network.studio.workspace import Workspace, available, snapshot


async def test_window_accepts_only_its_secret_and_origin_and_closes_with_the_window(tmp_path):
    closed = asyncio.Event()
    secret = secrets.token_urlsafe()
    async with TestServer(application(tmp_path, secret, closed)) as server, ClientSession() as client:
        origin = str(server.make_url("/")).rstrip("/")
        url = server.make_url("/session")
        async with client.get(server.make_url("/"), headers={"Host": "other.invalid"}) as response:
            assert response.status == 403
        async with client.get(server.make_url("/")) as response:
            assert "frame-ancestors 'none'" in response.headers["Content-Security-Policy"]
            assert secret not in await response.text()
        for source, token in [(origin, "wrong"), ("https://other.invalid", secret)]:
            with pytest.raises(WSServerHandshakeError) as refusal:
                await client.ws_connect(url, origin=source, protocols=[token])
            assert refusal.value.status == 403
        async with client.ws_connect(url, origin=origin, protocols=[secret]) as socket:
            assert "computer" in await socket.receive_json()
            await socket.send_json({"action": "refresh"})
            assert (await socket.receive_json())["state"] == {"screen": "welcome"}
            assert await socket.receive_json() == {"done": "refresh"}
            with pytest.raises(WSServerHandshakeError):
                await client.ws_connect(url, origin=origin, protocols=[secret])
            await socket.send_json({"action": "quit"})
            await socket.receive()
        await closed.wait()


async def test_dashboard_pause_and_resume_preserve_policy_and_plan(tmp_path):
    node = await Node(created(tmp_path, "Studio"), "Studio").start()
    try:
        path = tmp_path / "settings.toml"
        path.write_text(f"gateway_port = {node.gateway.port}\n")
        workspace = Workspace(tmp_path, lambda event: None)
        for pause in (True, False):
            await workspace.operate(dict(action="share", pause=pause))
            view = await asyncio.to_thread(snapshot, tmp_path)
            assert view["paused"] == pause
            assert view["devices"][0]["lending"] != pause
            assert view["devices"][0]["lends"]
        assert path.read_text() == f"gateway_port = {node.gateway.port}\n"
    finally:
        await node.close()


async def test_recommendation_uses_unique_admitted_names_and_local_models_first(tmp_path, fake_hub):
    me = created(tmp_path / "a", "home")
    other = paired(tmp_path / "b", me, None, name="Desk")
    settings = tmp_path / "a" / "settings.toml"
    settings.write_text('ask_only = ["Desk"]\n')
    models = [await tiny_model("small", "tiny-Q4_K_M.gguf"), await tiny_model("local", "small-Q8_0.gguf")]
    devices = [dict(ready=["local"]), dict(device=other.device, name="Desk", ready=["small"], lending=True)]
    assert available(devices, models, identity.settings(me.root), manifest.own(me)) == ["local", "small"]
    paired(tmp_path / "c", me, None, name="Desk")
    assert available(devices, models, identity.settings(me.root), manifest.own(me)) == ["local"]


async def test_plan_requires_a_matching_confirmation_before_catalogue_changes(tmp_path, fake_hub):
    node = await Node(created(tmp_path, "Office"), "Office").start()
    try:
        (tmp_path / "settings.toml").write_text(f"gateway_port = {node.gateway.port}\n")
        events = []
        work = Workspace(tmp_path, events.append)
        work.settings["starter"] = {"repository": "example/tiny-GGUF", "file": "tiny-Q4_K_M.gguf"}
        await work.operate({"action": "preview"})
        assert events[-1]["plan"]["hosts"] == ["Office"]
        assert not catalogue.load(tmp_path).models
        with pytest.raises(ValueError, match="placement"):
            await work.operate({"action": "add", "sha256": "wrong"})
        assert not catalogue.load(tmp_path).models
        await work.operate({"action": "preview"})
        await work.operate({"action": "add", "sha256": events[-1]["plan"]["sha256"]})
        assert catalogue.load(tmp_path).models[0].file == "tiny-Q4_K_M.gguf"
        assert not fake_hub
    finally:
        await node.close()


async def test_comparison_requires_explicit_consent_and_clears_the_question(tmp_path):
    events = asyncio.Queue()
    work = Workspace(tmp_path, events.put_nowait)
    for answer in ("true", False, True):
        task = asyncio.create_task(work.confirm("000123", "Laptop", "computer", "Desk"))
        assert (await events.get())["confirm"]["digits"] == "000123"
        work.question.set_result(answer)
        assert await task is (answer is True)
        assert work.question is None


@pytest.mark.parametrize("accept", [False, True])
async def test_guest_join_compares_the_real_pairing_code_before_saving(tmp_path, monkeypatch, accept):
    from gramscii_network import pairing
    from gramscii_network.cli.network import join

    owner = created(tmp_path / "owner", "My network")
    root = tmp_path / "guest"
    monkeypatch.setenv("GRAMSCII_NETWORK_HOME", str(root))
    events = asyncio.Queue()
    guest = Workspace(root, events.put_nowait)
    host = Workspace(owner.root, events.put_nowait)

    async def confirm(digits, request):
        return await host.confirm(digits, request["name"], request["kind"], None)

    invitation = pairing.Invitation(lambda request: manifest.welcome(owner, request, None, True), confirm)
    async with TestServer(invitation.app()) as server:

        async def connect():
            if accept:
                await join(f"127.0.0.1:{server.port}", dialog=guest)
            else:
                with pytest.raises(SystemExit, match="Not joined"):
                    await join(f"127.0.0.1:{server.port}", dialog=guest)

        task = asyncio.create_task(connect())
        code = (await events.get())["digits"]
        assert (await events.get())["confirm"]["digits"] == code
        host.question.set_result(True)
        check = (await events.get())["confirm"]
        assert check["digits"] == code and check["name"] == owner.network
        assert not (root / "identity.json").exists()
        guest.question.set_result(accept)
        assert len(code.replace(" ", "")) == 6 and code.replace(" ", "").isdigit()
        if accept:
            await task
            assert not identity.load(root).invites
            assert manifest.own(owner).admits(identity.load(root).device)
        else:
            await task
            assert not (root / "identity.json").exists()
