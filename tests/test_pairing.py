import hashlib
import json

import pytest
from aiohttp import ClientSession
from aiohttp.test_utils import TestServer
from conftest import created, paired

from gramscii_network import identity, manifest, pairing

_, PUBLIC = identity.device_key()
REQUEST = {"key": PUBLIC, "name": "Laptop di Anna", "kind": "computer"}


def _bundle(request: dict) -> dict:
    return {"network": "home", "for": request}


async def _invited(confirm):
    invitation = pairing.Invitation(_bundle, confirm)
    server = TestServer(invitation.app(), host="127.0.0.1")
    await server.start_server()
    return invitation, server


async def test_both_devices_show_the_same_code_and_the_bundle_arrives_only_after_the_confirmation():
    shown = {}

    async def confirm(digits, request):
        shown["inviter"], shown["request"] = digits, request
        return True

    invitation, server = await _invited(confirm)
    bundle = await pairing.join("127.0.0.1", server.port, REQUEST, lambda digits: shown.setdefault("joiner", digits))
    await server.close()
    assert bundle == {"network": "home", "for": REQUEST}
    assert shown["inviter"] == shown["joiner"] and len(shown["joiner"]) == 7
    assert shown["request"]["name"] == "Laptop di Anna"
    assert invitation.done.result() is True


async def test_a_refusal_sends_nothing():
    async def confirm(digits, request):
        return False

    invitation, server = await _invited(confirm)
    with pytest.raises(SystemExit, match="refused on the other device"):
        await pairing.join("127.0.0.1", server.port, REQUEST, lambda digits: None)
    await server.close()
    assert invitation.done.result() is False


async def test_a_changed_request_breaks_the_commitment():
    async def confirm(digits, request):
        raise AssertionError("no code may be shown for a request that broke its commitment")

    invitation, server = await _invited(confirm)
    nonce, public = b"n" * 32, b"p" * 32
    honest = json.dumps(REQUEST, sort_keys=True)
    commitment = hashlib.sha256(public + nonce + honest.encode()).digest()
    _, other = identity.device_key()
    async with ClientSession() as session:
        base = f"http://127.0.0.1:{server.port}"
        await session.post(f"{base}/commit", json={"commitment": pairing._b64(commitment)})
        # A device in the middle swaps the key to certify for its own, keeping the name the owner expects.
        swapped = json.dumps(REQUEST | {"key": other}, sort_keys=True)
        reveal = {"public": pairing._b64(public), "nonce": pairing._b64(nonce), "request": swapped}
        async with session.post(f"{base}/reveal", json=reveal) as response:
            assert response.status == 403
        # The invitation is spent: nobody can try again.
        async with session.post(f"{base}/commit", json={"commitment": pairing._b64(commitment)}) as response:
            assert response.status == 409
    await server.close()
    assert invitation.done.result() is False


async def test_a_name_that_could_write_to_the_owner_s_terminal_is_refused_before_any_code():
    async def confirm(digits, request):
        raise AssertionError("the owner may not be asked about a request that is not valid")

    invitation, server = await _invited(confirm)
    with pytest.raises(SystemExit, match="not valid"):
        await pairing.join("127.0.0.1", server.port, REQUEST | {"name": "\x1b[2J"}, lambda digits: None)
    await server.close()
    assert invitation.done.result() is False


def test_without_a_server_every_device_holds_the_network_key(tmp_path):
    first = created(tmp_path / "a", "home")
    second = paired(tmp_path / "b", first, None)
    assert (second.role, second.network, second.network_id) == ("mesh", "home", first.network_id)
    assert second.device != first.device and second.invites
    assert (tmp_path / "b" / "network.key").stat().st_mode & 0o777 == 0o600
    with pytest.raises(SystemExit):
        paired(tmp_path / "b", first, None)


def test_with_a_server_only_the_server_holds_the_network_key(tmp_path):
    server = created(tmp_path / "s", "office", server=True)
    member = paired(tmp_path / "m", server, {"device": server.device, "addresses": ["10.0.0.2"], "port": 8470})
    assert (server.role, member.role) == ("server", "member")
    assert member.server["device"] == server.device
    assert server.invites and not member.invites and not (tmp_path / "m" / "network.key").exists()
    assert manifest.load(tmp_path / "m").admits(member.device)
