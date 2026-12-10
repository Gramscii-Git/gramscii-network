import hashlib

import pytest
from aiohttp import ClientSession
from aiohttp.test_utils import TestServer
from conftest import paired

from gramscii_network import identity, pairing

_, PUBLIC = identity.device_key()


def _bundle(public: str) -> dict:
    return {"network": "home", "for": public}


async def _invited(confirm):
    invitation = pairing.Invitation(_bundle, confirm)
    server = TestServer(invitation.app(), host="127.0.0.1")
    await server.start_server()
    return invitation, server


async def test_both_devices_show_the_same_code_and_the_bundle_arrives_only_after_the_confirmation():
    shown = {}

    async def confirm(digits):
        shown["inviter"] = digits
        return True

    invitation, server = await _invited(confirm)
    bundle = await pairing.join("127.0.0.1", server.port, PUBLIC, lambda digits: shown.setdefault("joiner", digits))
    await server.close()
    assert bundle == {"network": "home", "for": PUBLIC}
    assert shown["inviter"] == shown["joiner"] and len(shown["joiner"]) == 7
    assert invitation.done.result() is True


async def test_a_refusal_sends_nothing():
    async def confirm(digits):
        return False

    invitation, server = await _invited(confirm)
    with pytest.raises(SystemExit, match="refused on the other device"):
        await pairing.join("127.0.0.1", server.port, PUBLIC, lambda digits: None)
    await server.close()
    assert invitation.done.result() is False


async def test_a_swapped_key_breaks_the_commitment():
    async def confirm(digits):
        raise AssertionError("no code may be shown for a key that broke its commitment")

    invitation, server = await _invited(confirm)
    nonce, public = b"n" * 32, b"p" * 32
    honest = hashlib.sha256(public + nonce + PUBLIC.encode()).digest()
    _, other = identity.device_key()
    async with ClientSession() as session:
        base = f"http://127.0.0.1:{server.port}"
        await session.post(f"{base}/commit", json={"commitment": pairing._b64(honest)})
        # A device in the middle swaps the key to certify for its own.
        reveal = {"public": pairing._b64(public), "nonce": pairing._b64(nonce), "certify": other}
        async with session.post(f"{base}/reveal", json=reveal) as response:
            assert response.status == 403
        # The invitation is spent: nobody can try again.
        async with session.post(f"{base}/commit", json={"commitment": pairing._b64(honest)}) as response:
            assert response.status == 409
    await server.close()
    assert invitation.done.result() is False


def test_without_a_server_every_device_holds_the_network_key(tmp_path):
    first = identity.create(tmp_path / "a", "home", server=False)
    second = paired(tmp_path / "b", first, None)
    assert (second.role, second.network, second.network_id) == ("mesh", "home", first.network_id)
    assert second.device != first.device and second.invites
    assert (tmp_path / "b" / "network.key").stat().st_mode & 0o777 == 0o600
    with pytest.raises(SystemExit):
        paired(tmp_path / "b", first, None)


def test_with_a_server_only_the_server_holds_the_network_key(tmp_path):
    server = identity.create(tmp_path / "s", "office", server=True)
    member = paired(tmp_path / "m", server, {"device": server.device, "addresses": ["10.0.0.2"], "port": 8470})
    assert (server.role, member.role) == ("server", "member")
    assert member.server["device"] == server.device
    assert server.invites and not member.invites and not (tmp_path / "m" / "network.key").exists()
