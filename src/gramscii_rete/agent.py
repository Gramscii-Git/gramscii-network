"""The program every device runs. It announces itself on the wifi, learns what the other devices hold, plans
which models it keeps, fetches them, and serves two doors:

- the gateway, on 127.0.0.1 only: any app on this device asks it for a model in the usual /v1 format, and it
  answers from this device when it holds the model, otherwise from a free device that does;
- the peer door, on the wifi, over TLS with the network's certificates: other devices ask it for the models this
  device holds."""

import asyncio
import logging
import signal
import time
from dataclasses import dataclass

import psutil
from aiohttp import ClientConnectorError, ClientError, ClientSession, ClientTimeout, web

from . import hardware, identity
from .backend import Busy, Files, Servers
from .catalogue import Catalogue, Model, load
from .discovery import SERVICE, Announcer, Seen
from .placement import RANK, Device, Plan, plan

log = logging.getLogger("gramscii-rete")

POLL = 5  # seconds between two readings of the peers
MISSES = 3  # failed readings after which a peer counts as unreachable
BUSY_LOAD = 70  # processor percent above which a "when-free" device stops lending
RETRY = 600  # seconds before a failed download is tried again


def _error(status: int, message: str, kind: str) -> web.Response:
    return web.json_response({"error": {"message": message, "type": kind}}, status=status)


@dataclass
class Peer:
    seen: Seen
    state: dict | None = None
    misses: int = 0


class Agent:
    def __init__(
        self,
        me: identity.Identity,
        settings: identity.Settings,
        catalogue: Catalogue,
        machine: hardware.Hardware,
        files: Files,
        servers: Servers,
    ):
        self.me = me
        self.settings = settings
        self.catalogue = catalogue
        self.machine = machine
        self.files = files
        self.servers = servers
        self.peers: dict[str, Peer] = {}
        self.load = 0.0
        self.plan = Plan({}, ())
        self.failed: dict[str, float] = {}
        self.client_ssl = me.context(server=False)
        self.session: ClientSession | None = None

    # What this device is and holds.

    def ready(self) -> list[str]:
        return [model.name for model in self.catalogue.models if self.files.ready(model)]

    def lending(self) -> bool:
        if self.settings.lend == "never":
            return False
        return self.settings.lend == "always" or self.load < BUSY_LOAD or self.servers.active > 0

    def device(self) -> Device:
        held = self.files.held(self.catalogue.models)
        return Device(
            self.me.device,
            self.machine.accelerator,
            hardware.memory_budget(self.machine, self.settings.max_memory),
            hardware.disk_budget(self.machine, held),
        )

    def state(self) -> dict:
        own = self.device()
        return {
            "device": self.me.device,
            "name": self.machine.name,
            "network": self.me.network_id,
            "catalogue": self.catalogue.digest,
            "accelerator": own.accelerator,
            "memory": own.memory,
            "disk": own.disk,
            "ready": self.ready(),
            "lending": self.lending(),
            "active": self.servers.active,
        }

    # The network.

    def seen(self, device: str, seen: Seen | None) -> None:
        if seen is None:
            if self.peers.pop(device, None):
                log.info("device %s left", device)
        elif device in self.peers:
            self.peers[device].seen = seen
        else:
            self.peers[device] = Peer(seen)
            log.info("found device %s at %s", device, ", ".join(seen.addresses))

    async def _read(self, peer: Peer) -> None:
        for address in peer.seen.addresses:
            try:
                async with self.session.get(
                    f"https://{address}:{peer.seen.port}/state",
                    ssl=self.client_ssl,
                    server_hostname=identity.hostname(peer.seen.device),
                    timeout=ClientTimeout(total=4),
                ) as response:
                    if response.status == 200:
                        peer.state, peer.misses = await response.json(), 0
                        return
            except (ClientError, TimeoutError, OSError):
                continue
        peer.misses += 1
        if peer.misses >= MISSES:
            peer.state = None

    def replan(self) -> None:
        devices = [self.device()]
        for peer in self.peers.values():
            state = peer.state
            if state and state["catalogue"] == self.catalogue.digest:
                devices.append(Device(state["device"], state["accelerator"], state["memory"], state["disk"]))
        new = plan(devices, self.catalogue.models)
        if new.holds.get(self.me.device) != self.plan.holds.get(self.me.device):
            log.info("this device keeps: %s", ", ".join(new.holds[self.me.device]) or "nothing")
        self.plan = new

    async def watch(self) -> None:
        psutil.cpu_percent(interval=None)
        while True:
            self.load = psutil.cpu_percent(interval=None)
            await asyncio.gather(*(self._read(peer) for peer in list(self.peers.values())))
            self.replan()
            await asyncio.sleep(POLL)

    async def fetch(self) -> None:
        """Downloads, one at a time, the models the plan gives this device."""
        while True:
            await asyncio.sleep(POLL)
            if not self.settings.download:
                continue
            now = time.monotonic()
            for name in self.plan.holds.get(self.me.device, ()):
                model = self.catalogue.get(name)
                if self.files.ready(model) or now - self.failed.get(name, -RETRY) < RETRY:
                    continue
                log.info("downloading %s (%.1f GB)", name, model.bytes / 1e9)
                try:
                    await self.files.fetch(model, self.session)
                    log.info("%s is ready", name)
                except (ClientError, TimeoutError, OSError, ValueError) as error:
                    self.failed[name] = time.monotonic()
                    log.warning("download of %s failed, retrying in %d minutes: %s", name, RETRY // 60, error)
                break

    # Serving.

    async def _relay(
        self, request: web.Request, url: str, body: bytes, answered_by: str, **options
    ) -> web.StreamResponse:
        async with self.session.post(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            timeout=ClientTimeout(total=None, sock_connect=10, sock_read=600),
            **options,
        ) as upstream:
            response = web.StreamResponse(
                status=upstream.status,
                headers={
                    "Content-Type": upstream.headers.get("Content-Type", "application/json"),
                    "X-Gramscii-Rete-Device": answered_by,
                },
            )
            await response.prepare(request)
            async for chunk in upstream.content.iter_any():
                await response.write(chunk)
            await response.write_eof()
            return response

    async def _serve_here(self, request: web.Request, model: Model, body: bytes) -> web.StreamResponse:
        try:
            url = await self.servers.acquire(model)
        except Busy:
            return _error(503, f"{self.machine.name} has no free memory for {model.name} now", "busy")
        try:
            return await self._relay(request, f"{url}/v1/{request.match_info['tail']}", body, self.machine.name)
        finally:
            self.servers.release(model)

    def _lenders(self, model: Model) -> list[Peer]:
        lenders = [
            peer
            for peer in self.peers.values()
            if peer.state and peer.state["lending"] and model.name in peer.state["ready"]
        ]
        return sorted(
            lenders, key=lambda peer: (RANK[peer.state["accelerator"]], peer.state["active"], peer.state["device"])
        )

    async def _request(self, request: web.Request) -> tuple[Model | None, bytes, web.Response | None]:
        body = await request.read()
        try:
            name = (await request.json()).get("model")
        except ValueError:
            return None, body, _error(400, "the body is not JSON", "invalid_request_error")
        model = self.catalogue.get(name) if isinstance(name, str) else None
        if model is None:
            return None, body, _error(404, f"the network's catalogue has no model {name!r}", "model_not_found")
        return model, body, None

    async def gateway(self, request: web.Request) -> web.StreamResponse:
        model, body, refusal = await self._request(request)
        if refusal:
            return refusal
        if self.files.ready(model):
            return await self._serve_here(request, model, body)
        for peer in self._lenders(model):
            for address in peer.seen.addresses:
                try:
                    return await self._relay(
                        request,
                        f"https://{address}:{peer.seen.port}/v1/{request.match_info['tail']}",
                        body,
                        peer.state["name"],
                        ssl=self.client_ssl,
                        server_hostname=identity.hostname(peer.seen.device),
                    )
                except ClientConnectorError as error:
                    log.warning("%s did not answer for %s: %s", peer.state["name"], model.name, error)
        return _error(503, f"no free device on the network holds {model.name} now", "unavailable")

    async def lend(self, request: web.Request) -> web.StreamResponse:
        model, body, refusal = await self._request(request)
        if refusal:
            return refusal
        if not self.files.ready(model):
            return _error(404, f"{self.machine.name} does not hold {model.name}", "model_not_found")
        if not self.lending():
            return _error(503, f"{self.machine.name} is busy with its owner's work", "busy")
        return await self._serve_here(request, model, body)

    async def models(self, request: web.Request) -> web.Response:
        where: dict[str, list[str]] = {name: [self.machine.name] for name in self.ready()}
        for peer in self.peers.values():
            if peer.state and peer.state["lending"]:
                for name in peer.state["ready"]:
                    where.setdefault(name, []).append(peer.state["name"])
        return web.json_response(
            {
                "object": "list",
                "data": [
                    {"id": model.name, "object": "model", "owned_by": "gramscii-rete", "devices": where[model.name]}
                    for model in self.catalogue.models
                    if model.name in where
                ],
            }
        )

    async def network(self, request: web.Request) -> web.Response:
        names = {self.me.device: self.machine.name}
        names.update({peer.state["device"]: peer.state["name"] for peer in self.peers.values() if peer.state})
        return web.json_response(
            {
                "network": self.me.network,
                "devices": [self.state()] + [peer.state for peer in self.peers.values() if peer.state],
                "unreachable": sorted(device for device, peer in self.peers.items() if not peer.state),
                "plan": [
                    {"device": device, "name": names.get(device, "?"), "models": list(models)}
                    for device, models in sorted(self.plan.holds.items())
                ],
                "homeless": list(self.plan.homeless),
            }
        )

    async def peer_state(self, request: web.Request) -> web.Response:
        return web.json_response(self.state())

    def gateway_app(self) -> web.Application:
        app = web.Application(client_max_size=64 << 20)
        app.router.add_get("/v1/models", self.models)
        app.router.add_post("/v1/{tail:.+}", self.gateway)
        app.router.add_get("/network", self.network)
        return app

    def peer_app(self) -> web.Application:
        app = web.Application(client_max_size=64 << 20)
        app.router.add_get("/state", self.peer_state)
        app.router.add_post("/v1/{tail:.+}", self.lend)
        return app


async def _site(app: web.Application, host: str, port: int, ssl=None) -> web.AppRunner:
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    await web.TCPSite(runner, host, port, ssl_context=ssl).start()
    return runner


async def run(root) -> None:
    me = identity.load(root)
    settings = identity.settings(root)
    files = Files(root / "models")
    machine = hardware.detect(files.root)
    servers = Servers(files, hardware.memory_budget(machine, settings.max_memory), settings.llama_server, root / "logs")
    agent = Agent(me, settings, load(), machine, files, servers)
    agent.session = ClientSession()
    runners = [
        await _site(agent.gateway_app(), "127.0.0.1", settings.gateway_port),
        await _site(agent.peer_app(), "0.0.0.0", settings.peer_port, me.context(server=True)),
    ]
    announcer = Announcer(SERVICE, me.device, settings.peer_port, {"network": me.network_id}, me.network_id, agent.seen)
    await announcer.start()
    tasks = [asyncio.create_task(job) for job in (agent.watch(), agent.fetch(), servers.reap())]
    log.info(
        "%s is in network %s; apps on this device use http://127.0.0.1:%d/v1",
        machine.name,
        me.network,
        settings.gateway_port,
    )
    stop = asyncio.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        asyncio.get_running_loop().add_signal_handler(sig, stop.set)
    await stop.wait()
    for task in tasks:
        task.cancel()
    await announcer.stop()
    await servers.close()
    for runner in runners:
        await runner.cleanup()
    await agent.session.close()
