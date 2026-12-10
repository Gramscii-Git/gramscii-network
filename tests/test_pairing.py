import pytest
from aiohttp import ClientSession
from aiohttp.test_utils import TestServer

from gramscii_rete import identity, pairing

BUNDLE = {"network": "home", "certificate": "PEM", "key": "SECRET"}


async def _invited(confirm):
    invitation = pairing.Invitation(BUNDLE, confirm)
    server = TestServer(invitation.app(), host="127.0.0.1")
    await server.start_server()
    return invitation, server


async def test_both_devices_show_the_same_code_and_the_bundle_arrives_only_after_the_confirmation():
    shown = {}

    async def confirm(digits):
        shown["inviter"] = digits
        return True

    invitation, server = await _invited(confirm)
    bundle = await pairing.join("127.0.0.1", server.port, lambda digits: shown.setdefault("joiner", digits))
    await server.close()
    assert bundle == BUNDLE
    assert shown["inviter"] == shown["joiner"] and len(shown["joiner"]) == 7
    assert invitation.done.result() is True


async def test_a_refusal_sends_nothing():
    async def confirm(digits):
        return False

    invitation, server = await _invited(confirm)
    with pytest.raises(SystemExit, match="refused on the other device"):
        await pairing.join("127.0.0.1", server.port, lambda digits: None)
    await server.close()
    assert invitation.done.result() is False


async def test_a_key_that_is_not_the_committed_one_is_refused():
    async def confirm(digits):
        raise AssertionError("no code may be shown for a key that broke its commitment")

    invitation, server = await _invited(confirm)
    async with ClientSession() as session:
        base = f"http://127.0.0.1:{server.port}"
        await session.post(f"{base}/commit", json={"commitment": pairing._b64(b"x" * 32)})
        async with session.post(
            f"{base}/reveal",
            json={
                "public": pairing._b64(b"y" * 32),
                "nonce": pairing._b64(b"z" * 32),
            },
        ) as response:
            assert response.status == 403
        # The invitation is spent: a second device cannot try again.
        async with session.post(f"{base}/commit", json={"commitment": pairing._b64(b"x" * 32)}) as response:
            assert response.status == 409
    await server.close()
    assert invitation.done.result() is False


def test_a_joined_device_belongs_to_the_same_network(tmp_path):
    first = identity.create(tmp_path / "a", "home")
    second = identity.join(tmp_path / "b", first.bundle())
    assert second.network == "home" and second.network_id == first.network_id and second.device != first.device
    assert (tmp_path / "b" / "network.key").stat().st_mode & 0o777 == 0o600
    with pytest.raises(SystemExit):
        identity.join(tmp_path / "b", first.bundle())
