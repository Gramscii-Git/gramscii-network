"""The peer door: the TLS door the other computers of the network reach. It answers only the computers the manifest
admits, each showing the certificate it declares (phones reach the phone door, phones.py), and serves what this
device's role offers them: on every device its state, the models it lends and the model files it holds; without a
server its catalogue, its manifest and a new network key; on the server, registrations, and the model files it fetches
for its members."""

import logging
import time
from typing import TYPE_CHECKING

from aiohttp import web

from . import identity, manifest, peers
from .discovery import Seen
from .peers import Peer
from .reports import Once, contained
from .serving import DEVICE, TAIL, error

if TYPE_CHECKING:
    from .agent import Agent

log = logging.getLogger("gramscii-network")


class Door:
    def __init__(self, agent: "Agent"):
        self.agent = agent
        self.runner: web.AppRunner | None = None
        self.address: tuple[tuple[str, ...], int] | None = None
        self.refused = Once("devices refused at the door")
        self.phones = Once("phones refused at the door between computers")
        self.registrations = Once("registrations refused")
        self.impostors = Once("registrations as another device")

    @web.middleware
    async def admitted(self, request: web.Request, handler) -> web.StreamResponse:
        """The door answers only a computer the manifest admits, showing the certificate it declared."""
        agent = self.agent
        ssl_object = request.transport.get_extra_info("ssl_object") if request.transport else None
        if ssl_object is None:
            return error(403, "this door speaks only TLS", "not_admitted")
        device = identity.device_of(ssl_object.getpeercert())
        der = ssl_object.getpeercert(binary_form=True)
        shown = manifest.fingerprint(der)
        if device is not None and not agent.manifest.admits(device, shown):
            agent.reread_manifest()  # an invitation on this device may have just declared it
        entry = agent.manifest.get(device) if device is not None else None
        if entry is not None and entry.kind != "computer":
            # A phone reaches only the phone door: here it could lend, register or hand over a network key.
            self.phones.warn(
                f"phone {entry.name} tried the door between computers, from {request.remote}: refused", device
            )
            return error(403, "only computers reach this door", "not_admitted")
        if device is None or not agent.manifest.admits(device, shown):
            self.refused.warn(
                f"device {device}, from {request.remote}, is not admitted by this device's manifest", device
            )
            return error(403, "this device is not admitted to the network", "not_admitted")
        request[DEVICE] = device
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
        try:
            data = await request.json()
            state, port = peers.checked(data["state"]), data["port"]
            if not isinstance(port, int):
                raise ValueError(f"its port is {port!r}")
        except (KeyError, TypeError, ValueError) as wrong:
            self.registrations.warn(f"the registration of {request[DEVICE]} is refused: {wrong}", request[DEVICE])
            return error(400, f"this registration is refused: {wrong}", "invalid_request_error")
        device = state["device"]
        if state["network"] != agent.me.network_id or device == agent.me.device:
            return error(400, "this registration is not for this network's server", "invalid_request_error")
        if device != request[DEVICE]:
            self.impostors.warn(
                f"device {request[DEVICE]} registered as {device}, which its certificate does not name", request[DEVICE]
            )
            return error(403, "a device registers only as the device its certificate names", "forbidden")
        if device not in agent.peers:
            log.info("device %s registered from %s", state["name"], request.remote)
        agent.peers[device] = Peer(Seen(device, (request.remote,), port), state)
        agent.replan()
        return web.json_response(agent.view())

    async def file(self, request: web.Request) -> web.StreamResponse:
        """A model file, for a device that downloads it from this one rather than from the hub: from the server for a
        member, from a device that holds it for a device without a server. A device other than the server gives only
        the files it holds, and only while it lends."""
        agent = self.agent
        held = agent.catalogue.holding(request.match_info["sha256"])
        if held is None:
            return error(404, "the catalogue has no such file", "not_found")
        model, weights = held
        if agent.me.role != "server":
            if not agent.files.ready(weights):
                return error(404, f"{agent.machine.name} does not hold this file", "not_found")
            if not agent.lending():
                return error(503, f"{agent.machine.name} is busy with its owner's work", "busy")
        if agent.files.ready(weights):
            return web.FileResponse(agent.files.path(weights))
        if model.name not in agent.keeper.mirroring and time.monotonic() >= agent.keeper.waiting.get(model.name, 0):
            agent.later(agent.keeper.mirror(model))
        return error(503, f"the server is still fetching {model.name}", "preparing")

    def app(self) -> web.Application:
        role = self.agent.me.role
        app = web.Application(client_max_size=64 << 20, middlewares=[contained, self.admitted])
        app.router.add_get("/state", self.send_state)
        app.router.add_post(f"/v1/{TAIL}", self.agent.serving.lend)
        app.router.add_get("/files/{sha256:[0-9a-f]{64}}", self.file)
        if role == "mesh":
            app.router.add_get("/catalogue", self.send_catalogue)
            app.router.add_get("/manifest", self.send_manifest)
            app.router.add_post("/rekey", self.rekey)
        if role == "server":
            app.router.add_post("/register", self.register)
        return app

    async def open(self, hosts: str | tuple[str, ...], port: int) -> None:
        """Opens the door at each of `hosts` with the network's current key, closing the one opened before."""
        hosts = (hosts,) if isinstance(hosts, str) else tuple(hosts)
        await self.close()
        self.runner = web.AppRunner(self.app(), access_log=None, shutdown_timeout=1.0)
        await self.runner.setup()
        context = self.agent.me.context(server=True)
        for host in hosts:
            await web.TCPSite(self.runner, host, port, ssl_context=context).start()
        self.address = (hosts, port)

    async def reopen(self) -> None:
        """The door again where it was open, with the network's current key."""
        if self.address is not None:
            await self.open(*self.address)

    async def close(self) -> None:
        if self.runner is not None:
            await self.runner.cleanup()
            self.runner = None
