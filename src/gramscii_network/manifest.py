"""The network's manifest: every device admitted to the network, declared with its name, its kind and the very
certificate it was given, and every device revoked since. Each entry is signed with the network's key, so a device
may pass on entries it did not sign and no device without that key can forge one. A device's door answers only the
devices the manifest admits, each with the certificate it declares.

Revoking a device takes it out of the network. With a server, only the server holds the network's key, so marking
the device revoked is enough. Without a server every device holds that key, the revoked one too: the device that
revokes makes a new network key and hands it, over TLS, to every device that stays; a device that cannot be reached
then is revoked as well and pairs again."""

import base64
import datetime
import fcntl
import hashlib
import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from functools import cached_property
from pathlib import Path

from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

from . import identity
from .reports import Once

# A guest is a computer of a network without a server that holds no network key: it uses and lends models like any
# other, and can neither admit nor revoke a device nor serve phones.
KINDS = ("computer", "guest", "phone")
MOMENT = "%Y-%m-%dT%H:%M:%S.%fZ"  # UTC, as entries record when a device was admitted or revoked


def now() -> str:
    return datetime.datetime.now(datetime.UTC).strftime(MOMENT)


def fingerprint(der: bytes) -> str:
    return hashlib.sha256(der).hexdigest()


def check_declaration(name, kind) -> None:
    if not (isinstance(name, str) and 0 < len(name) <= 64 and name.isprintable()):
        raise ValueError("a device's name is 1 to 64 printable characters")
    if kind not in KINDS:
        raise ValueError(f"a device is a {' or a '.join(KINDS)}")


def check_request(request: dict) -> None:
    """What a device asks for when it pairs: a public key to certify, its name and its kind."""
    check_declaration(request.get("name"), request.get("kind"))
    if not isinstance(request.get("key"), str):
        raise ValueError("the request names no public key")
    serialization.load_pem_public_key(request["key"].encode())


@dataclass(frozen=True)
class Entry:
    device: str
    name: str
    kind: str
    certificate: str  # the device's certificate, PEM
    admitted: str  # UTC
    revoked: str | None  # UTC, or None while the device is admitted
    signature: str = field(compare=False)  # the network key's signature of every other field, base64

    def body(self) -> bytes:
        fields = asdict(self)
        del fields["signature"]
        return json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()

    @cached_property
    def fingerprint(self) -> str:
        der = x509.load_pem_x509_certificate(self.certificate.encode()).public_bytes(serialization.Encoding.DER)
        return fingerprint(der)


@dataclass(frozen=True)
class Manifest:
    entries: tuple[Entry, ...]  # one per device, by device id

    def get(self, device: str) -> Entry | None:
        return next((entry for entry in self.entries if entry.device == device), None)

    def unique_name(self, device: str) -> str | None:
        """Only an unambiguous admitted name can grant access by name."""
        entry = self.get(device)
        if entry and self.admits(device) and sum(item.name == entry.name for item in self.admitted) == 1:
            return entry.name
        return None

    def admits(self, device: str, certificate: str | None = None) -> bool:
        """Whether `device` is admitted, and when the fingerprint of the certificate it shows is given, whether
        that is the certificate it declared."""
        entry = self.get(device)
        return entry is not None and entry.revoked is None and certificate in (None, entry.fingerprint)

    @property
    def admitted(self) -> tuple[Entry, ...]:
        return tuple(entry for entry in self.entries if entry.revoked is None)

    @property
    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.export(), sort_keys=True).encode()).hexdigest()[:16]

    def export(self) -> list[dict]:
        return [asdict(entry) for entry in self.entries]


def signed(key: ec.EllipticCurvePrivateKey, **fields) -> Entry:
    unsigned = Entry(**fields, signature="")
    signature = key.sign(unsigned.body(), ec.ECDSA(hashes.SHA256()))
    return replace(unsigned, signature=base64.b64encode(signature).decode())


def merge(*manifests: Manifest) -> Manifest:
    """Entry by entry, a revocation outlasts the admission it revokes, so every device ends with the same manifest
    whatever the order of the exchanges."""
    latest: dict[str, Entry] = {}
    for held in manifests:
        for entry in held.entries:
            kept = latest.get(entry.device)
            if kept is None or _rank(entry) > _rank(kept):
                latest[entry.device] = entry
    return Manifest(tuple(latest[device] for device in sorted(latest)))


def _rank(entry: Entry) -> tuple:
    return entry.revoked is not None, entry.revoked or "", entry.signature


_refused = Once("refused manifest entries")


def verified(network_pem: bytes, entries: list[dict], who: str | None = None) -> Manifest:
    """Entries as another device, `who`, or manifest.json gives them: one the network's key did not sign, or whose
    certificate does not name its device, is left out, and so is an admission whose certificate that key did not
    sign. A revocation admits nothing, so it keeps the certificate a key since replaced signed. Entries that are not a
    list are all left out."""
    if not isinstance(entries, list):
        _refused.warn(f"a manifest that is not a list refused: {type(entries).__name__}", who)
        return Manifest(())
    authority = x509.load_pem_x509_certificate(network_pem)
    kept = []
    for item in entries:
        try:
            entry = Entry(**item)
            authority.public_key().verify(
                base64.b64decode(entry.signature, validate=True), entry.body(), ec.ECDSA(hashes.SHA256())
            )
            certificate = x509.load_pem_x509_certificate(entry.certificate.encode())
            if entry.revoked is None:
                certificate.verify_directly_issued_by(authority)
            if identity.names(certificate) != [entry.device]:
                raise ValueError(f"the certificate of {entry.device} names another device")
            check_declaration(entry.name, entry.kind)
            kept.append(entry)
        except (TypeError, ValueError, InvalidSignature, x509.ExtensionNotFound) as refusal:
            device = item.get("device") if isinstance(item, dict) else None
            _refused.warn(f"manifest entry for {device} refused: {str(refusal) or type(refusal).__name__}", who)
    return merge(Manifest(tuple(kept)))


# The file. The manifest, the network's certificate and key, and this device's certificate change together under one
# lock, so whoever reads them under it never sees a manifest signed by a key other than the network's.


@contextmanager
def _locked(root: Path) -> Iterator[None]:
    with (root / "manifest.lock").open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def _read(root: Path) -> Manifest:
    path = root / "manifest.json"
    if not path.exists():
        return Manifest(())
    return verified((root / "network.pem").read_bytes(), json.loads(path.read_text()))


def _save(root: Path, held: Manifest) -> None:
    identity.store(root / "manifest.json", (json.dumps(held.export(), indent=1) + "\n").encode(), secret=False)


def load(root: Path) -> Manifest:
    with _locked(root):
        return _read(root)


def update(root: Path, change: Callable[[Manifest], Manifest]) -> Manifest:
    with _locked(root):
        held = change(_read(root))
        _save(root, held)
        return held


def receive(root: Path, entries: list[dict], who: str | None = None) -> Manifest:
    """Takes in entries another device, `who`, passed on, keeping those the network's key signed."""
    with _locked(root):
        before = _read(root)
        held = merge(before, verified((root / "network.pem").read_bytes(), entries, who))
        if held.digest != before.digest:
            _save(root, held)
        return held


# Admitting and revoking: only a device that holds the network's key.


def declare(me: identity.Identity, device: str, name: str, kind: str, certificate: str) -> Entry:
    _, key = me.authority()
    entry = signed(key, device=device, name=name, kind=kind, certificate=certificate, admitted=now(), revoked=None)
    update(me.root, lambda held: merge(held, Manifest((entry,))))
    return entry


def own(me: identity.Identity) -> Manifest:
    """This device's manifest before it starts or invites: a device revoked, or never declared, may only pair
    again."""
    held = load(me.root)
    entry = held.get(me.device)
    if entry is None:
        raise ValueError("the manifest does not declare this device: it can only pair again")
    if entry.revoked is not None:
        raise ValueError("this device was revoked from the network: it can only pair again")
    return held


def create(root: Path, network: str, server: bool, name: str) -> identity.Identity:
    """A new network, with this device as the first one its manifest admits."""
    me = identity.create(root, network, server)
    declare(me, me.device, name, "computer", (root / "device.pem").read_text())
    return me


def welcome(me: identity.Identity, request: dict, server: dict | None, guest: bool = False) -> dict:
    """What a device that has just paired receives: its identity (identity.bundle), declared in the manifest, and
    the manifest itself. With `guest`, a computer is declared a guest, and gets no network key."""
    check_request(request)
    kind = "guest" if guest and request["kind"] == "computer" else request["kind"]
    bundle = me.bundle(request["key"], server, kind)
    declare(me, bundle["device"], request["name"], kind, bundle["device_certificate"])
    return bundle | {"manifest": load(me.root).export()}


def revoke(me: identity.Identity, device: str) -> Entry:
    """Marks a device revoked, with the network's key unchanged: enough where only a server holds that key."""
    _, key = me.authority()

    def change(held: Manifest) -> Manifest:
        entry = held.get(device)
        if entry is None:
            raise ValueError(f"the manifest has no device {device}")
        fields = asdict(entry)
        del fields["signature"]
        return merge(held, Manifest((signed(key, **(fields | {"revoked": now()})),)))

    return update(me.root, change).get(device)


def rekeyed(me: identity.Identity, gone: set[str]) -> dict[str, dict]:
    """A new network key for the devices that stay, the devices in `gone` revoked: for each computer that stays, this
    one included, what it installs (see `install`), endorsed with the current key; a guest's package holds no key.
    Phones that stay get certificates under the new key in the manifest, and no package: they never hold the
    network's key."""
    _, current = me.authority()
    authority, key = identity.new_authority(me.network)
    entries, certificates, computers = [], {}, set()
    kinds = {entry.device: entry.kind for entry in load(me.root).entries}
    for entry in load(me.root).entries:
        fields = asdict(entry)
        del fields["signature"]
        if entry.revoked is None and entry.device not in gone:
            public = x509.load_pem_x509_certificate(entry.certificate.encode()).public_key()
            fields["certificate"] = certificates[entry.device] = identity.pem(
                identity.certify(authority, key, entry.device, public)
            )
            if entry.kind in ("computer", "guest"):
                computers.add(entry.device)
        elif entry.revoked is None:
            fields["revoked"] = now()
        entries.append(signed(key, **fields))
    network_pem, network_key = identity.pem(authority), identity.key_pem(key).decode()
    endorsement = base64.b64encode(current.sign(network_pem.encode(), ec.ECDSA(hashes.SHA256()))).decode()
    exported = Manifest(tuple(entries)).export()
    return {
        device: {
            "network": network_pem,
            "endorsement": endorsement,
            "key": network_key if kinds[device] == "computer" else None,
            "certificate": certificates[device],
            "manifest": exported,
        }
        for device in computers
    }


def install(me: identity.Identity, package: dict) -> Manifest:
    """Installs a new network key handed over by `rekeyed`, after checking that the holder of the current key endorsed
    it, that the certificate is for this device's own key and that the new manifest admits this device with it."""
    current = x509.load_pem_x509_certificate((me.root / "network.pem").read_bytes()).public_key()
    try:
        current.verify(base64.b64decode(package["endorsement"]), package["network"].encode(), ec.ECDSA(hashes.SHA256()))
    except (InvalidSignature, ValueError):
        raise ValueError("the new network key is not endorsed by the current one") from None
    authority = x509.load_pem_x509_certificate(package["network"].encode())
    certificate = x509.load_pem_x509_certificate(package["certificate"].encode())
    own = serialization.load_pem_private_key((me.root / "device.key").read_bytes(), password=None)
    if package["key"] is not None:  # none for a guest
        network_key = serialization.load_pem_private_key(package["key"].encode(), password=None)
        if network_key.public_key().public_numbers() != authority.public_key().public_numbers():
            raise ValueError("the network key does not match its certificate")
    if certificate.public_key().public_numbers() != own.public_key().public_numbers():
        raise ValueError("the certificate is not for this device's key")
    try:
        certificate.verify_directly_issued_by(authority)
    except InvalidSignature:
        raise ValueError("the certificate is not signed by the new network key") from None
    held = verified(package["network"].encode(), package["manifest"])
    if not held.admits(me.device, fingerprint(certificate.public_bytes(serialization.Encoding.DER))):
        raise ValueError("the new manifest does not admit this device with its new certificate")
    with _locked(me.root):
        identity.store(me.root / "network.pem", package["network"].encode(), secret=False)
        if package["key"] is not None:
            identity.store(me.root / "network.key", package["key"].encode(), secret=True)
        identity.store(me.root / "device.pem", package["certificate"].encode(), secret=False)
        _save(me.root, held)
    return held
