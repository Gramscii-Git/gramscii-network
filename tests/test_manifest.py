"""The manifest on its own: who it admits, what it refuses, how copies merge and how a new key is handed over."""

from dataclasses import asdict

import pytest
from conftest import created, paired
from cryptography import x509
from cryptography.hazmat.primitives import serialization

from gramscii_network import identity, manifest


def _fingerprint(root) -> str:
    certificate = x509.load_pem_x509_certificate((root / "device.pem").read_bytes())
    return manifest.fingerprint(certificate.public_bytes(serialization.Encoding.DER))


def test_every_device_is_declared_with_its_name_its_kind_and_its_very_certificate(tmp_path):
    first = created(tmp_path / "a", "home")
    phone = paired(tmp_path / "p", first, None, name="Telefono di Anna", kind="phone")
    for root in (tmp_path / "a", tmp_path / "p"):
        held = manifest.load(root)
        assert held.admits(first.device, _fingerprint(tmp_path / "a"))
        assert held.admits(phone.device, _fingerprint(tmp_path / "p"))
    entry = manifest.load(tmp_path / "a").get(phone.device)
    assert (entry.name, entry.kind, entry.revoked) == ("Telefono di Anna", "phone", None)
    # Another certificate for the same device is not the declared one.
    assert not manifest.load(tmp_path / "a").admits(phone.device, _fingerprint(tmp_path / "a"))


def test_an_entry_the_network_s_key_did_not_sign_is_left_out(tmp_path):
    first = created(tmp_path / "a", "home")
    second = paired(tmp_path / "b", first, None)
    stranger = created(tmp_path / "s", "neighbour")
    genuine = manifest.load(tmp_path / "a").get(second.device)
    renamed = asdict(genuine) | {"name": "Someone else"}
    _, foreign_key = stranger.authority()
    fields = asdict(manifest.load(tmp_path / "s").get(stranger.device))
    del fields["signature"]
    foreign = asdict(manifest.signed(foreign_key, **fields))
    network = (tmp_path / "a" / "network.pem").read_bytes()
    assert manifest.verified(network, [renamed, foreign, {"device": "x"}]).entries == ()
    assert [entry.device for entry in manifest.verified(network, [asdict(genuine)]).entries] == [second.device]


def test_copies_merge_to_the_same_manifest_and_a_revocation_outlasts_its_admission(tmp_path):
    first = created(tmp_path / "a", "home")
    second = paired(tmp_path / "b", first, None)
    admitted = manifest.load(tmp_path / "a")
    revoked = manifest.Manifest((manifest.revoke(first, second.device),))
    assert manifest.merge(admitted, revoked) == manifest.merge(revoked, admitted)
    assert not manifest.merge(admitted, revoked).admits(second.device)
    assert manifest.merge(admitted, revoked).admits(first.device)


def test_a_request_names_a_key_a_printable_name_and_a_known_kind():
    _, public = identity.device_key()
    manifest.check_request({"key": public, "name": "Mac di Anna", "kind": "computer"})
    for wrong in ({"name": ""}, {"name": "x" * 65}, {"name": "a\nb"}, {"kind": "fridge"}, {"key": "not a key"}):
        with pytest.raises(ValueError):
            manifest.check_request({"key": public, "name": "Mac", "kind": "computer"} | wrong)


def test_a_new_key_installs_only_on_the_device_it_was_made_for(tmp_path):
    first = created(tmp_path / "a", "home")
    second = paired(tmp_path / "b", first, None)
    third = paired(tmp_path / "c", first, None)
    packages = manifest.rekeyed(first, {third.device})
    assert set(packages) == {first.device, second.device}
    with pytest.raises(ValueError, match="not for this device's key"):
        manifest.install(second, packages[first.device])
    old_network = second.network_id
    held = manifest.install(second, packages[second.device])
    assert second.network_id != old_network
    assert held.admits(second.device, _fingerprint(tmp_path / "b")) and not held.admits(third.device)
    # The revoked device stays declared as revoked, though its certificate belongs to the old key.
    assert held.get(third.device).revoked is not None
    # The revoked device's certificate and key belong to the old network only.
    assert manifest.verified((tmp_path / "c" / "network.pem").read_bytes(), held.export()).entries == ()


def test_a_device_the_manifest_does_not_declare_or_revoked_may_only_pair_again(tmp_path):
    first = created(tmp_path / "a", "home")
    second = paired(tmp_path / "b", first, None)
    assert manifest.own(first).admits(first.device, _fingerprint(tmp_path / "a"))
    # A certificate the network's key signed outside a pairing, so never declared.
    key, public = identity.device_key()
    undeclared = identity.join(tmp_path / "c", first.bundle(public, None, "computer"), key)
    manifest.receive(undeclared.root, manifest.load(first.root).export())
    with pytest.raises(ValueError, match="does not declare this device"):
        manifest.own(undeclared)
    manifest.revoke(first, second.device)
    manifest.receive(second.root, manifest.load(first.root).export())
    with pytest.raises(ValueError, match="was revoked"):
        manifest.own(second)
