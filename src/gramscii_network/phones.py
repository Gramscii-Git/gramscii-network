"""The doors a phone's browser reaches, on a computer that holds the network's key. A phone holds no network key and
shows no certificate in TLS, so:

- the certificate page, plain HTTP, hands out this computer's certificate for phones (identity.phone_authority),
  which the phone installs once after comparing its fingerprint with the one `gramscii-network phone` prints;
- the phone door, HTTPS with a certificate signed by it for this computer's addresses
  (identity.browser_certificate), serves the web app (built from the repository's web/ folder into web/ here),
  forwards pairing to the invitation `gramscii-network invite` opened on this computer, and answers a phone that
  opened a session by signing a challenge with its own key, the one the manifest declares for it.

Through the door a phone sees the network as the gateway does and asks its models, and reports what it could hold."""

import base64
import hashlib
import hmac
import html
import json
import logging
import math
import secrets
import ssl
import struct
import time
from pathlib import Path
from string import Template
from typing import TYPE_CHECKING

import segno
from aiohttp import ClientError, ClientTimeout, web
from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

from . import identity, pairing
from .discovery import addresses
from .reports import contained
from .serving import TAIL, error

if TYPE_CHECKING:
    from .agent import Agent

log = logging.getLogger("gramscii-network")

APP = Path(__file__).parent / "web"  # the built web app
TYPES = {".html": "text/html", ".js": "text/javascript", ".wasm": "application/wasm", ".css": "text/css"}
INVITATION = "invitation.json"  # written by `invite` while its invitation is open: the port it listens on
CHALLENGE = 60  # seconds a challenge may be answered
SESSION = 12 * 3600  # seconds a phone's session lasts
ONLINE = 60  # seconds since its last report a phone counts as online
REPORT = {"version": str, "storage": int, "memory": float, "wasm_memory": int, "gpu": str}  # what a phone reports
PHONE = web.RequestKey("phone", str)  # the phone a request comes from
# What the web app may load and reach: its own files and this door, nothing else. Its WebAssembly is compiled by the
# browser ('wasm-unsafe-eval'), and no script, style or frame comes from elsewhere or from inside a page.
GUARDED = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self'; connect-src 'self';"
        " img-src 'self'; manifest-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


def fingerprint(root: Path) -> str:
    """The SHA-256 fingerprint of the certificate phones install, as a phone shows it in the certificate's details."""
    der = x509.load_pem_x509_certificate((root / "phones.pem").read_bytes()).public_bytes(serialization.Encoding.DER)
    return " ".join(f"{byte:02X}" for byte in hashlib.sha256(der).digest())


def _certified_addresses(root: Path) -> set[str]:
    cert = x509.load_pem_x509_certificate((root / "browser.pem").read_bytes())
    names = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    return {str(ip) for ip in names.get_values_for_type(x509.IPAddress) if identity.private(str(ip))}


def setup_links(root: Path, settings: identity.Settings) -> list[dict]:
    """Only offer interfaces that the browser certificate names and the subnet policy allows."""
    covered = _certified_addresses(root)
    return [
        dict(address=ip, setup=f"http://{ip}:{settings.certificate_port}/", app=f"https://{ip}:{settings.phone_port}/")
        for ip in addresses(settings.subnets)
        if ip in covered
    ]


def qr_rows(url: str) -> list[list[int]]:
    """Include the QR quiet zone in the matrix sent to Studio."""
    return [list(row) for row in segno.make_qr(url).matrix_iter()]


def _reported(data: dict) -> dict:
    """The fields of a phone's report, each of its type or null."""
    kept = {}
    for key, kind in REPORT.items():
        value = data.get(key)
        accepted = (float, int) if kind is float else (kind,)
        wrong = (
            isinstance(value, bool) or not isinstance(value, accepted) or (isinstance(value, str) and len(value) > 200)
        )
        if value is not None and (wrong or (isinstance(value, float) and not math.isfinite(value))):
            raise ValueError(f"{key} is not a {kind.__name__}")
        kept[key] = value
    return kept


class Phones:
    def __init__(self, agent: "Agent"):
        self.agent = agent
        # A challenge carries until when it may be answered, signed with this key, so the door keeps none it gave:
        # who is not a phone of the network fills no memory and takes no phone's place, from however many addresses.
        self.key = secrets.token_bytes(32)
        # the bytes of a challenge a phone opened a session with -> until when it could be answered
        self.used: dict[bytes, float] = {}
        self.sessions: dict[str, tuple[str, float]] = {}  # token -> phone, until when
        self.reports: dict[str, dict] = {}  # phone -> its last report, with when it came
        self.runners: list[web.AppRunner] = []

    def online(self) -> list[dict]:
        """The phones that reported in the last ONLINE seconds and the manifest still admits."""
        now = time.monotonic()
        return [
            {key: value for key, value in report.items() if key != "seen"}
            for device, report in self.reports.items()
            if now - report["seen"] < ONLINE and self.agent.manifest.admits(device)
        ]

    # The certificate page.

    async def page(self, request: web.Request) -> web.Response:
        address = request.transport.get_extra_info("sockname")[0]
        if address not in _certified_addresses(self.agent.me.root):
            return error(
                400, "no certificate for this address, check the network and restart the agent", "invalid_address"
            )
        template = Template((Path(__file__).parent / "phone_setup.html").read_text())
        body = template.substitute(
            network=html.escape(self.agent.me.network),
            fingerprint=fingerprint(self.agent.me.root),
            app=f"https://{address}:{self.agent.settings.phone_port}/",
        )
        return web.Response(
            text=body,
            content_type="text/html",
            headers={
                **GUARDED,
                "Cache-Control": "no-store",
                "Content-Security-Policy": (
                    "default-src 'none'; style-src 'self'; base-uri 'none'; frame-ancestors 'none'"
                ),
            },
        )

    async def style(self, request: web.Request) -> web.Response:
        return web.FileResponse(Path(__file__).parent / "phone_setup.css", headers=GUARDED)

    async def certificate(self, request: web.Request) -> web.Response:
        der = x509.load_pem_x509_certificate((self.agent.me.root / "phones.pem").read_bytes()).public_bytes(
            serialization.Encoding.DER
        )
        return web.Response(
            body=der,
            content_type="application/x-x509-ca-cert",
            headers={"Content-Disposition": "attachment; filename=gramscii-network.crt"},
        )

    # The web app.

    @staticmethod
    def built() -> bool:
        return (APP / "index.html").is_file()

    async def app_file(self, request: web.Request) -> web.StreamResponse:
        path = APP / request.match_info.get("name", "index.html")
        if not self.built():
            return error(503, "the web app is not built: run web/build.sh in the repository", "not_built")
        if path.parent != APP or path.suffix not in TYPES or not path.is_file():
            return error(404, "no such file", "not_found")
        headers = {"Content-Type": TYPES[path.suffix], "Cache-Control": "no-cache", **GUARDED}
        return web.FileResponse(path, headers=headers)

    # Pairing.

    async def pair(self, request: web.Request) -> web.Response:
        """A step of pairing, forwarded to the invitation open on this computer, which asks its owner."""
        invitation = self.agent.me.root / INVITATION
        try:
            port = int(json.loads(invitation.read_text())["port"])
        except (OSError, ValueError, KeyError, TypeError):
            return error(409, "no invitation is open on this computer: run `gramscii-network invite` there", "closed")
        try:
            async with self.agent.session.post(
                f"http://127.0.0.1:{port}/{request.match_info['step']}",
                data=await request.read(),
                headers={"Content-Type": "application/json"},
                timeout=ClientTimeout(total=pairing.WINDOW + 30),
            ) as answer:
                body = await answer.json()
                if answer.status != 200:
                    kind = {403: "refused", 409: "in_use" if request.match_info["step"] == "commit" else "closed"}.get(
                        answer.status, "pairing"
                    )
                    return error(answer.status, str(body.get("error")), kind)
                return web.json_response(body)
        except (ClientError, TimeoutError, ValueError, AttributeError):
            return error(409, "the invitation on this computer has closed", "closed")

    # Sessions.

    async def challenge(self, request: web.Request) -> web.Response:
        """Until when it may be answered, 16 random bytes and their HMAC under this door's key, in base64."""
        told = struct.pack(">d", time.monotonic() + CHALLENGE) + secrets.token_bytes(16)
        challenge = base64.b64encode(told + hmac.digest(self.key, told, "sha256")).decode()
        return web.json_response({"challenge": challenge})

    def _given(self, challenge) -> bytes | None:
        """The bytes of a challenge this door gave, however its base64 is spelled; None for any other."""
        try:
            raw = base64.b64decode(challenge, validate=True)
        except (TypeError, ValueError):
            return None
        told, mac = raw[:24], raw[24:]
        if len(raw) != 56 or not hmac.compare_digest(mac, hmac.digest(self.key, told, "sha256")):
            return None
        return raw

    async def session(self, request: web.Request) -> web.Response:
        """A phone proves itself by signing a challenge (ECDSA P-256, SHA-256, DER) with the key the manifest declares
        for it; it gets a token for SESSION seconds, and any session it opened before ends."""
        try:
            data = await request.json()
        except ValueError:
            return error(400, "the body is not JSON", "invalid_request_error")
        if not isinstance(data, dict):
            return error(400, "the body is not a JSON object", "invalid_request_error")
        device, challenge, signature = data.get("device"), data.get("challenge"), data.get("signature")
        now = time.monotonic()
        raw = self._given(challenge) if isinstance(challenge, str) else None
        until = struct.unpack(">d", raw[:8])[0] if raw else 0
        if until < now:
            return error(403, "the challenge is unknown or expired: ask for a new one", "forbidden")
        self.agent.reread_manifest()  # an invitation on this computer may have just declared the phone
        entry = self.agent.manifest.get(device) if isinstance(device, str) else None
        if entry is None or entry.revoked is not None or entry.kind != "phone":
            return error(403, "the network admits no such phone: pair it again", "not_admitted")
        public = x509.load_pem_x509_certificate(entry.certificate.encode()).public_key()
        try:
            public.verify(base64.b64decode(signature, validate=True), raw, ec.ECDSA(hashes.SHA256()))
        except (InvalidSignature, TypeError, ValueError):
            return error(403, "the signature does not match this phone's key", "forbidden")
        self.used = {key: held for key, held in self.used.items() if held > now}
        if raw in self.used:
            return error(403, "the challenge is unknown or expired: ask for a new one", "forbidden")
        self.used[raw] = until
        # One session for each phone: however often it signs in, it holds no more than one token.
        self.sessions = {key: held for key, held in self.sessions.items() if held[1] > now and held[0] != device}
        token = secrets.token_urlsafe(32)
        self.sessions[token] = (device, now + SESSION)
        return web.json_response({"token": token, "network": self.agent.me.network, "name": entry.name})

    @web.middleware
    async def signed_in(self, request: web.Request, handler) -> web.StreamResponse:
        """Every /phone/ request but the two that open a session carries a session's token."""
        if not request.path.startswith("/phone/") or request.path in ("/phone/challenge", "/phone/session"):
            return await handler(request)
        device, until = self.sessions.get(request.headers.get("Authorization", "").removeprefix("Bearer "), ("", 0))
        if until < time.monotonic() or not self.agent.manifest.admits(device):
            return error(401, "this phone has no open session: open a new one", "unauthorized")
        request[PHONE] = device
        return await handler(request)

    async def report(self, request: web.Request) -> web.Response:
        """What a phone could hold: its storage quota, its memory, the WebAssembly memory it could take, its GPU."""
        device = request[PHONE]
        try:
            data = await request.json()
            if not isinstance(data, dict):
                raise ValueError("a report is a JSON object")
            report = _reported(data)
        except ValueError as refusal:
            return error(400, str(refusal), "invalid_request_error")
        entry = self.agent.manifest.get(device)
        if device not in self.reports:
            log.info("phone %s is online", entry.name)
        self.reports[device] = {"device": device, "name": entry.name, "kind": "phone", **report}
        self.reports[device]["seen"] = time.monotonic()
        return web.json_response({"kept": True})

    # The doors.

    def phone_app(self) -> web.Application:
        serving = self.agent.serving
        app = web.Application(client_max_size=64 << 20, middlewares=[contained, self.signed_in])
        app.router.add_get("/", self.app_file)
        app.router.add_get("/{name:[A-Za-z0-9_.-]+}", self.app_file)
        app.router.add_post("/pair/{step:commit|reveal}", self.pair)
        app.router.add_get("/phone/challenge", self.challenge)
        app.router.add_post("/phone/session", self.session)
        app.router.add_post("/phone/report", self.report)
        app.router.add_get("/phone/network", serving.network)
        app.router.add_get("/phone/v1/models", serving.models)
        app.router.add_post(f"/phone/v1/{TAIL}", serving.for_phone)
        return app

    def page_app(self) -> web.Application:
        app = web.Application(middlewares=[contained])
        app.router.add_get("/", self.page)
        app.router.add_get("/phone_setup.css", self.style)
        app.router.add_get("/gramscii-network.crt", self.certificate)
        return app

    async def open(self, hosts: str | tuple[str, ...], phone_port: int, certificate_port: int) -> None:
        """Opens both doors at each of `hosts`, the phone door with a certificate made now for this computer's current
        addresses."""
        hosts = (hosts,) if isinstance(hosts, str) else tuple(hosts)
        await self.close()
        me = self.agent.me
        own = addresses(self.agent.settings.subnets)
        certificate = identity.browser_certificate(me, sorted({*own, "127.0.0.1"}))
        identity.store(me.root / "browser.pem", certificate.encode(), secret=False)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.load_cert_chain(me.root / "browser.pem", me.root / "device.key")
        for app, port, tls in ((self.phone_app(), phone_port, context), (self.page_app(), certificate_port, None)):
            runner = web.AppRunner(app, access_log=None, shutdown_timeout=1.0)
            await runner.setup()
            self.runners.append(runner)
            for host in hosts:
                await web.TCPSite(runner, host, port, ssl_context=tls).start()

    async def close(self) -> None:
        for runner in self.runners:
            await runner.cleanup()
        self.runners = []
