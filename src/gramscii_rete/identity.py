"""The network's key and this device's certificate. Every paired device holds the network key, so any of them
can pair a new one; devices only talk over TLS where both sides show a certificate signed by that key."""

import datetime
import hashlib
import json
import os
import secrets
import ssl
import tomllib
from dataclasses import dataclass
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

SETTINGS = """\
# lend: "when-free" lends this device's models while its processor is not busy with the owner's work,
# "always" lends them whatever it is doing, "never" only uses the network.
lend = "when-free"
# download: true fetches the models the plan gives this device; false keeps only the files already here.
download = true
# max_memory_gb: a ceiling on the memory models may take here; leave it out to let the device decide.
peer_port = 8470
gateway_port = 8471
llama_server = "llama-server"
"""


def home() -> Path:
    return Path(os.environ.get("GRAMSCII_RETE_HOME", Path.home() / ".gramscii-rete"))


@dataclass(frozen=True)
class Settings:
    lend: str
    download: bool
    max_memory: int | None
    peer_port: int
    gateway_port: int
    llama_server: str


def settings(root: Path) -> Settings:
    data = tomllib.loads((root / "settings.toml").read_text())
    if data["lend"] not in ("when-free", "always", "never"):
        raise SystemExit(f"settings.toml: lend must be when-free, always or never, not {data['lend']!r}")
    max_gb = data.get("max_memory_gb")
    return Settings(
        data["lend"],
        bool(data["download"]),
        None if max_gb is None else int(max_gb * (1 << 30)),
        int(data["peer_port"]),
        int(data["gateway_port"]),
        data["llama_server"],
    )


@dataclass(frozen=True)
class Identity:
    root: Path
    network: str  # the network's name, chosen at creation
    device: str  # this device's id

    @property
    def network_id(self) -> str:
        """Who can tell that two devices share a network: a digest of the network certificate."""
        der = x509.load_pem_x509_certificate((self.root / "network.pem").read_bytes()).public_bytes(
            serialization.Encoding.DER
        )
        return hashlib.sha256(der).hexdigest()[:16]

    def bundle(self) -> dict:
        """What a new device receives when it is paired."""
        return {
            "network": self.network,
            "certificate": (self.root / "network.pem").read_text(),
            "key": (self.root / "network.key").read_text(),
        }

    def context(self, server: bool) -> ssl.SSLContext:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER if server else ssl.PROTOCOL_TLS_CLIENT)
        context.minimum_version = ssl.TLSVersion.TLSv1_3
        context.load_verify_locations(self.root / "network.pem")
        context.load_cert_chain(self.root / "device.pem", self.root / "device.key")
        context.verify_mode = ssl.CERT_REQUIRED
        return context


def hostname(device: str) -> str:
    """The name a device's certificate carries: a client reaching a peer by address checks it against this."""
    return f"{device}.gramscii-rete"


def _write(path: Path, data: bytes, secret: bool) -> None:
    path.write_bytes(data)
    path.chmod(0o600 if secret else 0o644)


def _key_pem(key: ec.EllipticCurvePrivateKey) -> bytes:
    return key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    )


def _certificate(subject: str, key, issuer: x509.Certificate | None, issuer_key, authority: bool) -> x509.Certificate:
    now = datetime.datetime.now(datetime.UTC)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, subject)])
    public = key.public_key()
    issuer_public = issuer_key.public_key()
    builder = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(issuer.subject if issuer else name)
        .public_key(public)
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=3650))
        .add_extension(x509.BasicConstraints(ca=authority, path_length=0 if authority else None), critical=True)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(public), critical=False)
        .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(issuer_public), critical=False)
    )
    if authority:
        builder = builder.add_extension(
            x509.KeyUsage(False, False, False, False, False, True, True, False, False), critical=True
        )
    else:
        builder = (
            builder.add_extension(
                x509.KeyUsage(True, False, False, False, False, False, False, False, False), critical=True
            )
            .add_extension(
                x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH, ExtendedKeyUsageOID.CLIENT_AUTH]),
                critical=False,
            )
            .add_extension(x509.SubjectAlternativeName([x509.DNSName(hostname(subject))]), critical=False)
        )
    return builder.sign(issuer_key, hashes.SHA256())


def _prepare(root: Path) -> None:
    if (root / "identity.json").exists():
        raise SystemExit(f"{root} already belongs to a network")
    root.mkdir(parents=True, exist_ok=True)
    root.chmod(0o700)


def _install(root: Path, network: str, certificate: x509.Certificate, key) -> Identity:
    device = secrets.token_hex(6)
    _write(root / "network.pem", certificate.public_bytes(serialization.Encoding.PEM), secret=False)
    _write(root / "network.key", _key_pem(key), secret=True)
    device_key = ec.generate_private_key(ec.SECP256R1())
    device_certificate = _certificate(device, device_key, certificate, key, authority=False)
    _write(root / "device.pem", device_certificate.public_bytes(serialization.Encoding.PEM), secret=False)
    _write(root / "device.key", _key_pem(device_key), secret=True)
    if not (root / "settings.toml").exists():
        _write(root / "settings.toml", SETTINGS.encode(), secret=False)
    _write(root / "identity.json", json.dumps({"network": network, "device": device}).encode(), secret=False)
    return Identity(root, network, device)


def create(root: Path, network: str) -> Identity:
    _prepare(root)
    key = ec.generate_private_key(ec.SECP256R1())
    return _install(root, network, _certificate(f"gramscii-rete {network}", key, None, key, authority=True), key)


def join(root: Path, bundle: dict) -> Identity:
    _prepare(root)
    certificate = x509.load_pem_x509_certificate(bundle["certificate"].encode())
    key = serialization.load_pem_private_key(bundle["key"].encode(), password=None)
    return _install(root, bundle["network"], certificate, key)


def load(root: Path) -> Identity:
    path = root / "identity.json"
    if not path.exists():
        raise SystemExit("This device is in no network yet: run `gramscii-rete create` or `gramscii-rete join`.")
    data = json.loads(path.read_text())
    return Identity(root, data["network"], data["device"])
