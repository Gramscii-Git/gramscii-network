"""The network's key and this device's certificate. Devices only talk over TLS where both sides show a certificate
signed by the network's key. Without a server every device holds that key, so any of them can pair a new one; with
a server only the server holds it. A device's own private key never leaves it. Which devices the network admits is
the manifest's to say (manifest.py)."""

import datetime
import hashlib
import ipaddress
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
# phone_port serves the web app to phones over HTTPS, certificate_port the certificate for phones they install first.
phone_port = 8472
certificate_port = 8473
# idle_minutes: how long a model stays loaded without requests.
idle_minutes = 5
# answer_seconds: how long a request waits for the next piece of its answer before it is given up.
answer_seconds = 600
# subnets: the networks this device opens its doors and announces itself on, such as ["192.168.1.0/24"];
# leave it out to use every network it is on.
# ask_only: the devices, by name or id, this device's apps and phones send requests to besides this device itself,
# such as ["Mac Studio"], since the device that answers a request reads it; leave it out to use every device.
"""
BROWSER_DAYS = 365  # how long the phone door's certificate lasts: phones accept at most 398 days
# Where the certificate phones install may vouch for a server: private and loopback addresses only, never the internet.
PRIVATE = tuple(
    ipaddress.ip_network(network)
    for network in (
        "10.0.0.0/8",
        "172.16.0.0/12",
        "192.168.0.0/16",
        "127.0.0.0/8",
        "169.254.0.0/16",
        "fc00::/7",
        "fe80::/10",
        "::1/128",
    )
)


def private(address: str) -> bool:
    """Whether the certificate phones install may vouch for `address`."""
    return any(ipaddress.ip_address(address) in network for network in PRIVATE)


BACKDATE = datetime.timedelta(minutes=5)  # a certificate is valid from this long before it is signed, for slow clocks


def home() -> Path:
    return Path(os.environ.get("GRAMSCII_NETWORK_HOME", Path.home() / ".gramscii-network"))


@dataclass(frozen=True)
class Settings:
    lend: str
    download: bool
    max_memory: int | None
    peer_port: int
    gateway_port: int
    llama_server: str
    phone_port: int
    certificate_port: int
    idle: int = 300  # seconds a model stays loaded without requests
    answer: int = 600  # seconds a request waits for the next piece of its answer
    subnets: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = ()  # where the doors open; () for everywhere
    ask_only: tuple[str, ...] = ()  # the devices, by name or id, this device's requests may go to; () for all

    def asks(self, device: str, name: str | None) -> bool:
        """Whether this device's apps and phones may send a request to the device with this id and, when it is one
        the manifest declares for it alone, this name."""
        return not self.ask_only or device in self.ask_only or (name is not None and name in self.ask_only)


def settings(root: Path) -> Settings:
    """The settings in settings.toml; stops the command, saying which one is wrong, when one cannot be read."""
    path = root / "settings.toml"
    try:
        data = tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError as wrong:
        raise SystemExit(f"{path} is not TOML: {wrong}") from None
    lend = data.get("lend", "when-free")
    if lend not in ("when-free", "always", "never"):
        raise SystemExit(f"{path}: lend must be when-free, always or never, not {lend!r}")

    def number(key: str, default, least: float = 1, most: float = 65535):
        value = data.get(key, default)
        if isinstance(value, bool) or not isinstance(value, int | float) or not least <= value <= most:
            raise SystemExit(f"{path}: {key} must be a number from {least:g} to {most:g}, not {value!r}")
        return value

    llama_server = data.get("llama_server", "llama-server")
    if not isinstance(llama_server, str) or not llama_server:
        raise SystemExit(f"{path}: llama_server must name a program, not {llama_server!r}")
    try:
        subnets = tuple(ipaddress.ip_network(subnet, strict=False) for subnet in data.get("subnets", []))
    except (TypeError, ValueError) as wrong:
        raise SystemExit(f'{path}: subnets must be a list of networks such as "192.168.1.0/24": {wrong}') from None
    ask_only = data.get("ask_only", [])
    if not isinstance(ask_only, list) or not all(isinstance(name, str) and name for name in ask_only):
        raise SystemExit(f'{path}: ask_only must be a list of device names or ids, such as ["Mac Studio"]')
    max_gb = data.get("max_memory_gb")
    return Settings(
        lend,
        bool(data.get("download", True)),
        None if max_gb is None else int(number("max_memory_gb", None, 0.1, 1 << 20) * (1 << 30)),
        int(number("peer_port", 8470)),
        int(number("gateway_port", 8471)),
        llama_server,
        int(number("phone_port", 8472)),  # settings written before phones joined lack the two
        int(number("certificate_port", 8473)),
        int(number("idle_minutes", 5, 0.5, 24 * 60) * 60),
        int(number("answer_seconds", 600, 10, 24 * 3600)),
        subnets,
        tuple(ask_only),
    )


def within(address: str, subnets: tuple) -> bool:
    """Whether the settings let this device use `address`: every address when they name no subnet."""
    return not subnets or any(ipaddress.ip_address(address) in subnet for subnet in subnets)


@dataclass(frozen=True)
class Identity:
    root: Path
    network: str  # the network's name, chosen at creation
    device: str  # this device's id
    role: str  # "mesh" without a server, "server", or "member" of a network with a server
    server: dict | None  # for a member, how to reach the server: its device id, addresses and port

    @property
    def invites(self) -> bool:
        return (self.root / "network.key").exists()

    @property
    def network_id(self) -> str:
        """Who can tell that two devices share a network: a digest of the network certificate."""
        der = x509.load_pem_x509_certificate((self.root / "network.pem").read_bytes()).public_bytes(
            serialization.Encoding.DER
        )
        return hashlib.sha256(der).hexdigest()[:16]

    def authority(self) -> tuple[x509.Certificate, ec.EllipticCurvePrivateKey]:
        """The network's certificate and key; only a device that invites holds the key."""
        certificate = x509.load_pem_x509_certificate((self.root / "network.pem").read_bytes())
        key = serialization.load_pem_private_key((self.root / "network.key").read_bytes(), password=None)
        return certificate, key

    def bundle(self, public_key: str, server: dict | None, kind: str) -> dict:
        """What a new device receives when it is paired: a new device id, its certificate for the public key it
        sent, and the network's key too for a computer in a network without a server. A phone never holds it."""
        authority, authority_key = self.authority()
        device = secrets.token_hex(6)
        certificate = certify(authority, authority_key, device, serialization.load_pem_public_key(public_key.encode()))
        return {
            "network": self.network,
            "device": device,
            "certificate": (self.root / "network.pem").read_text(),
            "device_certificate": pem(certificate),
            "key": (self.root / "network.key").read_text() if server is None and kind == "computer" else None,
            "server": server,
        }

    def context(self, server: bool) -> ssl.SSLContext:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER if server else ssl.PROTOCOL_TLS_CLIENT)
        context.minimum_version = ssl.TLSVersion.TLSv1_3
        context.load_verify_locations(self.root / "network.pem")
        context.load_cert_chain(self.root / "device.pem", self.root / "device.key")
        context.verify_mode = ssl.CERT_REQUIRED
        return context


SUFFIX = ".gramscii-network"


def hostname(device: str) -> str:
    """The name a device's certificate carries: a client reaching a peer by address checks it against this."""
    return f"{device}{SUFFIX}"


def device_of(certificate: dict) -> str | None:
    """The device a verified peer certificate names, as `ssl.SSLObject.getpeercert()` gives it."""
    names = [value for kind, value in certificate.get("subjectAltName", ()) if kind == "DNS" and value.endswith(SUFFIX)]
    return names[0].removesuffix(SUFFIX) if len(names) == 1 else None


def store(path: Path, data: bytes, secret: bool) -> None:
    """Writes a file whole or not at all, readable only by this user when it is secret, from its first byte."""
    partial = path.with_name(path.name + ".part")
    partial.unlink(missing_ok=True)
    handle = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600 if secret else 0o644)
    with os.fdopen(handle, "wb") as out:
        out.write(data)
    partial.chmod(0o600 if secret else 0o644)  # whatever the umask took away from a file that is not secret
    partial.replace(path)


def key_pem(key: ec.EllipticCurvePrivateKey) -> bytes:
    return key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    )


def pem(certificate: x509.Certificate) -> str:
    return certificate.public_bytes(serialization.Encoding.PEM).decode()


def names(certificate: x509.Certificate) -> list[str]:
    """The device ids a certificate's subjectAltName carries."""
    alternative = certificate.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    return [
        name.removesuffix(SUFFIX) for name in alternative.get_values_for_type(x509.DNSName) if name.endswith(SUFFIX)
    ]


def new_authority(network: str) -> tuple[x509.Certificate, ec.EllipticCurvePrivateKey]:
    """A new network key and its certificate."""
    key = ec.generate_private_key(ec.SECP256R1())
    return _certificate(f"gramscii-network {network}", key.public_key(), None, key, authority=True), key


def certify(authority: x509.Certificate, authority_key, device: str, public) -> x509.Certificate:
    """A certificate for the device `device` and its public key, signed by the network's key."""
    return _certificate(device, public, authority, authority_key, authority=False)


def _certificate(
    subject: str, public, issuer: x509.Certificate | None, issuer_key, authority: bool
) -> x509.Certificate:
    now = datetime.datetime.now(datetime.UTC)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, subject)])
    issuer_public = issuer_key.public_key()
    builder = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(issuer.subject if issuer else name)
        .public_key(public)
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - BACKDATE)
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


def phone_authority(me: Identity) -> tuple[x509.Certificate, ec.EllipticCurvePrivateKey]:
    """The certificate phones install to trust this computer's phone door, and its key, which never leaves this
    computer and is not the network's: a phone trusts one computer, not every holder of the network's key. Its name
    constraints confine it to the network's device names and to private addresses, so even its key cannot vouch for
    a site on the internet. Made the first time this computer opens its phone door."""
    path, key_path = me.root / "phones.pem", me.root / "phones.key"
    if not path.exists():
        key = ec.generate_private_key(ec.SECP256R1())
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, f"gramscii-network {me.network}, {me.device}")])
        now = datetime.datetime.now(datetime.UTC)
        permitted = [x509.DNSName(SUFFIX.removeprefix(".")), *(x509.IPAddress(network) for network in PRIVATE)]
        certificate = (
            x509.CertificateBuilder()
            .subject_name(name)
            .issuer_name(name)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - BACKDATE)
            .not_valid_after(now + datetime.timedelta(days=3650))
            .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
            .add_extension(x509.KeyUsage(False, False, False, False, False, True, True, False, False), critical=True)
            .add_extension(x509.NameConstraints(permitted_subtrees=permitted, excluded_subtrees=None), critical=True)
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
            .sign(key, hashes.SHA256())
        )
        store(key_path, key_pem(key), secret=True)
        store(path, pem(certificate).encode(), secret=False)
    certificate = x509.load_pem_x509_certificate(path.read_bytes())
    return certificate, serialization.load_pem_private_key(key_path.read_bytes(), password=None)


def browser_certificate(me: Identity, addresses: list[str]) -> str:
    """A certificate for this device's own key that a phone's browser accepts once this computer's certificate for
    phones is installed on it (phone_authority): it names those of `addresses` that certificate may vouch for, as one
    name outside its constraints would make a browser refuse the whole certificate, serves TLS only and lasts
    BROWSER_DAYS. PEM."""
    authority, authority_key = phone_authority(me)
    own = serialization.load_pem_private_key((me.root / "device.key").read_bytes(), password=None).public_key()
    now = datetime.datetime.now(datetime.UTC)
    names = [
        x509.DNSName(hostname(me.device)),
        *(x509.IPAddress(ipaddress.ip_address(address)) for address in addresses if private(address)),
    ]
    certificate = (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, me.device)]))
        .issuer_name(authority.subject)
        .public_key(own)
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - BACKDATE)
        .not_valid_after(now + datetime.timedelta(days=BROWSER_DAYS))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(x509.KeyUsage(True, False, False, False, False, False, False, False, False), critical=True)
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .add_extension(x509.SubjectAlternativeName(names), critical=False)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(own), critical=False)
        .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(authority_key.public_key()), critical=False)
        .sign(authority_key, hashes.SHA256())
    )
    return pem(certificate)


def _prepare(root: Path) -> None:
    if (root / "identity.json").exists():
        raise SystemExit(f"{root} already belongs to a network")
    root.mkdir(parents=True, exist_ok=True)
    root.chmod(0o700)


def _save(root: Path, network: str, device: str, role: str, server: dict | None) -> Identity:
    if not (root / "settings.toml").exists():
        store(root / "settings.toml", SETTINGS.encode(), secret=False)
    record = {"network": network, "device": device, "role": role, "server": server}
    store(root / "identity.json", json.dumps(record).encode(), secret=False)
    return Identity(root, network, device, role, server)


def device_key() -> tuple[ec.EllipticCurvePrivateKey, str]:
    """A new device key and its public half, as PEM."""
    key = ec.generate_private_key(ec.SECP256R1())
    public = key.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    return key, public.decode()


def create(root: Path, network: str, server: bool) -> Identity:
    _prepare(root)
    authority, key = new_authority(network)
    store(root / "network.pem", pem(authority).encode(), secret=False)
    store(root / "network.key", key_pem(key), secret=True)
    device = secrets.token_hex(6)
    own, _ = device_key()
    store(root / "device.pem", pem(certify(authority, key, device, own.public_key())).encode(), secret=False)
    store(root / "device.key", key_pem(own), secret=True)
    return _save(root, network, device, "server" if server else "mesh", None)


def join(root: Path, bundle: dict, key: ec.EllipticCurvePrivateKey) -> Identity:
    _prepare(root)
    store(root / "network.pem", bundle["certificate"].encode(), secret=False)
    if bundle["key"] is not None:
        store(root / "network.key", bundle["key"].encode(), secret=True)
    store(root / "device.pem", bundle["device_certificate"].encode(), secret=False)
    store(root / "device.key", key_pem(key), secret=True)
    return _save(root, bundle["network"], bundle["device"], "member" if bundle["server"] else "mesh", bundle["server"])


def remember_server(me: Identity, addresses: list[str]) -> None:
    """A member keeps where its server is now, so it finds it after a restart: the addresses the server was last
    seen at, or those its owner gave with `gramscii-network server`."""
    me.server["addresses"] = list(addresses)
    record = {"network": me.network, "device": me.device, "role": me.role, "server": me.server}
    store(me.root / "identity.json", json.dumps(record).encode(), secret=False)


def load(root: Path) -> Identity:
    path = root / "identity.json"
    if not path.exists():
        raise SystemExit("This device is in no network yet: run `gramscii-network create` or `gramscii-network join`.")
    data = json.loads(path.read_text())
    return Identity(root, data["network"], data["device"], data["role"], data["server"])
