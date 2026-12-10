"""The peer door: the TLS door the other computers of the network reach. It answers only the computers the manifest
admits, each showing the certificate it declares (phones reach the phone door, phones.py), and serves what this
device's role offers them: on every device its state and the models it lends; without a server its catalogue, its
manifest and a new network key; on the server, registrations and model files."""

import logging
from typing import TYPE_CHECKING

from aiohttp import web
from cryptography import x509

from . import identity, manifest
from .discovery import Seen
from .peers import Peer
from .serving import error

if TYPE_CHECKING:
    from .agent import Agent

log = logging.getLogger("gramscii-network")

DEVICE = web.RequestKey("device", str)  # the admitted device a request comes from
CERTIFICATE = web.RequestKey("certificate", x509.Certificate)  # the certificate it showed


class Door:
    def __init__(self, agent: "Agent"):
        self.agent = agent
        self.runner: web.AppRunner | None = None
        self.address: tuple[str, int] | None = None
        self.refused: set[str] = set()  # devices already reported as refused
        self.waiting: set[str] = set()  # devices paired before the manifest, already reported as answered

    @web.middleware
    async def admitted(self, request: web.Request, handler) -> web.StreamResponse:
        """The door answers only a computer the manifest admits, showing the certificate it declared."""
        agent = self.agent
        ssl_object = request.transport.get_extra_info("ssl_object") if request.transport else None
        if ssl_object is None:
            return error(403, "this door speaks only TLS", "not_admitted")
        device = identity.device_of(ssl_object.getpeercert())
        der = ssl_object.getpeercert(binary_form=True)
        certificate = x509.load_der_x509_certificate(der)
        shown = manifest.fingerprint(der)
        if device is not None and not agent.manifest.admits(device, shown):
            agent.reread_manifest()  # an invitation on this device may have just declared it
        entry = agent.manifest.get(device) if device is not None else None
        if entry is not None and entry.kind != "computer":
            # A phone reaches only the phone door: here it could lend, register or hand over a network key.
            log.warning("phone %s tried the door between computers, from %s: refused", entry.name, request.remote)
            return error(403, "only computers reach this door", "not_admitted")
        if device is not None and agent.manifest.adoptable(device, certificate):
            if device not in self.waiting:
                self.waiting.add(device)
                log.info(
                    "device %s, paired before the network had a manifest, is answered until it is declared", device
                )
        elif device is None or not agent.manifest.admits(device, shown):
            if device not in self.refused:
                self.refused.add(device)
                log.warning(
                    "device %s, from %s, is not admitted by this device's manifest: refused", device, request.remote
                )
            return error(403, "this device is not admitted to the network", "not_admitted")
        self.refused.discard(device)
        request[DEVICE] = device
        request[CERTIFICATE] = certificate
        return await handler(request)

    async def send_state(self, request: web.Request) -> web.Response:
        return web.json_response(self.agent.state())

    async def send_catalogue(self, request: web.Request) -> web.Response:
        return web.json_response(self.agent.catalogue.export())

    async def send_manifest(self, request: web.Request) -> web.Response:
        return web.json_response(self.agent.manifest.export())

    async def rekey(self, request: web.Request) -> web.Response:
        try:
            manifest.install(self.agent.me, await request.json())
        except (KeyError, TypeError, ValueError) as refusal:
            return error(400, f"the new network key was refused: {refusal}", "invalid_request_error")
        log.info("device %s handed this device the network's new key", request[DEVICE])
        self.agent.later(self.agent.rekeyed())
        return web.json_response({"installed": True})

    async def register(self, request: web.Request) -> web.Response:
        agent = self.agent
        data = await request.json()
        state = data["state"]
        device = state["device"]
        if state["network"] != agent.me.network_id or device == agent.me.device:
            return error(400, "this registration is not for this network's server", "invalid_request_error")
        if device != request[DEVICE]:
            log.warning(
                "a device registering from %s spoke for %s, which its certificate does not name", request.remote, device
            )
            return error(403, "a device registers only as the device its certificate names", "forbidden")
        if agent.manifest.get(device) is None:
            if "kind" not in state:
                return error(400, "this device runs a gramscii-network older than manifests: upgrade it", "upgrade")
            try:
                manifest.check_declaration(state["name"], state["kind"])
            except ValueError as refusal:
                return error(400, str(refusal), "invalid_request_error")
            manifest.declare(agent.me, device, state["name"], state["kind"], identity.pem(request[CERTIFICATE]))
            agent.reread_manifest()
            log.info("device %s, paired before the network had a manifest, is now declared in it", state["name"])
        if device not in agent.peers:
            log.info("device %s registered from %s", state["name"], request.remote)
        agent.peers[device] = Peer(Seen(device, (request.remote,), int(data["port"])), state)
        agent.replan()
        return web.json_response(agent.view())

    async def file(self, request: web.Request) -> web.StreamResponse:
        """A model file, for a member that downloads it from the server."""
        agent = self.agent
        model = agent.catalogue.by_file(request.match_info["file"])
        if model is None:
            return error(404, "the catalogue has no such file", "not_found")
        if agent.files.ready(model):
            return web.FileResponse(agent.files.path(model))
        if model.name not in agent.mirroring:
            agent.later(agent.mirror(model))
        return error(503, f"the server is still fetching {model.name}", "preparing")

    def app(self) -> web.Application:
        role = self.agent.me.role
        app = web.Application(client_max_size=64 << 20, middlewares=[self.admitted])
        app.router.add_get("/state", self.send_state)
        app.router.add_post("/v1/{tail:.+}", self.agent.serving.lend)
        if role == "mesh":
            app.router.add_get("/catalogue", self.send_catalogue)
            app.router.add_get("/manifest", self.send_manifest)
            app.router.add_post("/rekey", self.rekey)
        if role == "server":
            app.router.add_post("/register", self.register)
            app.router.add_get("/files/{file}", self.file)
        return app

    async def open(self, host: str, port: int) -> None:
        """Opens the door with the network's current key, closing the one opened before."""
        await self.close()
        self.runner = web.AppRunner(self.app(), access_log=None, shutdown_timeout=1.0)
        await self.runner.setup()
        await web.TCPSite(self.runner, host, port, ssl_context=self.agent.me.context(server=True)).start()
        self.address = (host, port)

    async def reopen(self) -> None:
        """The door again where it was open, with the network's current key."""
        if self.address is not None:
            await self.open(*self.address)

    async def close(self) -> None:
        if self.runner is not None:
            await self.runner.cleanup()
            self.runner = None
