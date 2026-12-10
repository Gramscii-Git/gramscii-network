"""The program every device runs. It learns what the other devices hold, keeps the models the plan gives it, and
serves two doors:

- the gateway, on 127.0.0.1 only: any app on this device asks it for a model in the usual /v1 format, and it
  answers from this device when it holds the model, otherwise from a free device that does;
- the peer door, on the network, over TLS with the network's certificates: other devices ask it for the models
  this device holds.

Without a server ("mesh") every device reads every other, merges their catalogues and computes the plan itself.
In a network with a server, members register with the server every few seconds and receive from it the other
devices, the plan and the catalogue; they download the model files from the server, which fetches each file from
Hugging Face once. Requests still go straight from the device that asks to the device that answers."""

import asyncio
import logging
import signal
import time
from dataclasses import dataclass, field

import psutil
from aiohttp import ClientConnectorError, ClientError, ClientResponseError, ClientSession, ClientTimeout, web

from . import __version__, catalogue, hardware, identity
from .backend import Busy, Downloading, Files, Servers
from .discovery import SERVICE, Announcer, Seen, addresses
from .placement import RANK, Device, Plan, plan

log = logging.getLogger("gramscii-network")

POLL = 5  # seconds between two rounds of reading the network
MISSES = 3  # rounds without news after which a device counts as unreachable
BUSY_LOAD = 70  # processor percent above which a "when-free" device stops lending
RETRY = 600  # seconds before a failed download is tried again
PREPARING = 30  # seconds before asking again for a file the server is still fetching


def _error(status: int, message: str, kind: str) -> web.Response:
    return web.json_response({"error": {"message": message, "type": kind}}, status=status)


def source(me: identity.Identity, model: catalogue.Model, client_ssl) -> tuple[str, dict]:
    """Where this device downloads a model's file from: the server for a member, Hugging Face otherwise."""
    if me.role != "member":
        return model.url, {}
    server = me.server
    return (
        f"https://{server['addresses'][0]}:{server['port']}/files/{model.file}",
        {"ssl": client_ssl, "server_hostname": identity.hostname(server["device"])},
    )


@dataclass
class Peer:
    seen: Seen
    state: dict | None = None
    misses: int = 0
    heard: float = field(default_factory=time.monotonic)


class Agent:
    def __init__(
        self,
        me: identity.Identity,
        settings: identity.Settings,
        machine: hardware.Hardware,
        files: Files,
        servers: Servers,
    ):
        self.me = me
        self.settings = settings
        self.machine = machine
        self.files = files
        self.servers = servers
        self.catalogue = catalogue.load(me.root)
        self.written = self._stamp()
        self.peers: dict[str, Peer] = {}
        self.load = 0.0
        self.plan = Plan({}, ())
        self.waiting: dict[str, float] = {}  # model name -> when its download may be tried again
        self.mirroring: set[str] = set()
        self.background: set[asyncio.Task] = set()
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
        return Device(
            self.me.device,
            self.machine.accelerator,
            hardware.memory_budget(self.machine, self.settings.max_memory),
            hardware.disk_budget(self.machine, self.files.held(self.catalogue.models)),
            self.settings.lend != "never",
        )

    def state(self) -> dict:
        own = self.device()
        return {
            "device": self.me.device,
            "name": self.machine.name,
            "version": __version__,
            "network": self.me.network_id,
            "catalogue": self.catalogue.digest,
            "accelerator": own.accelerator,
            "memory": own.memory,
            "disk": own.disk,
            "lends": own.lends,
            "ready": self.ready(),
            "lending": self.lending(),
            "active": self.servers.active,
        }

    # The catalogue.

    def _stamp(self) -> float:
        path = self.me.root / "catalogue.json"
        return path.stat().st_mtime if path.exists() else 0.0

    def _keep(self, new: catalogue.Catalogue) -> None:
        if new.digest != self.catalogue.digest:
            self.catalogue = new
            catalogue.save(self.me.root, new)
            log.info("catalogue: %s", ", ".join(model.name for model in new.models) or "empty")
        self.written = self._stamp()

    def _reread(self) -> None:
        """Takes in what `gramscii-network add` or `remove` wrote to catalogue.json while the agent runs."""
        if self._stamp() != self.written:
            self._keep(catalogue.merge(self.catalogue, catalogue.load(self.me.root)))

    # The network.

    def seen(self, device: str, seen: Seen | None) -> None:
        """What the wifi announcements say. Without a server they make the peers; a member uses them only to follow
        the server to a new address."""
        if self.me.role == "member":
            if seen is not None and device == self.me.server["device"]:
                self.me.server["addresses"] = list(seen.addresses)
            return
        if self.me.role == "server":
            return
        if seen is None:
            if self.peers.pop(device, None):
                log.info("device %s left", device)
        elif device in self.peers:
            self.peers[device].seen = seen
        else:
            self.peers[device] = Peer(seen)
            log.info("found device %s at %s", device, ", ".join(seen.addresses))

    async def _call(self, seen: Seen, method: str, path: str, **options):
        """One request to a device of the network, trying its addresses in turn; None when none answers."""
        for address in seen.addresses:
            try:
                async with self.session.request(
                    method,
                    f"https://{address}:{seen.port}{path}",
                    ssl=self.client_ssl,
                    server_hostname=identity.hostname(seen.device),
                    timeout=ClientTimeout(total=4),
                    **options,
                ) as response:
                    if response.status == 200:
                        return await response.json()
            except (ClientError, TimeoutError, OSError):
                continue
        return None

    def replan(self) -> None:
        devices = [self.device()]
        for peer in self.peers.values():
            state = peer.state
            if state and state["catalogue"] == self.catalogue.digest:
                devices.append(
                    Device(state["device"], state["accelerator"], state["memory"], state["disk"], state["lends"])
                )
        self._take(plan(devices, self.catalogue.models))

    def _take(self, new: Plan) -> None:
        if new.holds.get(self.me.device) != self.plan.holds.get(self.me.device):
            log.info("this device keeps: %s", ", ".join(new.holds.get(self.me.device, ())) or "nothing")
        self.plan = new

    async def _mesh_round(self) -> None:
        peers = list(self.peers.values())
        states = await asyncio.gather(*(self._call(peer.seen, "GET", "/state") for peer in peers))
        for peer, state in zip(peers, states, strict=True):
            if state is None:
                peer.misses += 1
                if peer.misses >= MISSES:
                    peer.state = None
                continue
            if state["device"] != peer.seen.device:
                log.warning("device %s spoke for %s: not believed", peer.seen.device, state["device"])
                peer.misses += 1
                if peer.misses >= MISSES:
                    peer.state = None
                continue
            peer.state, peer.misses = state, 0
            if state["catalogue"] != self.catalogue.digest:
                entries = await self._call(peer.seen, "GET", "/catalogue")
                if entries is not None:
                    self._keep(catalogue.merge(self.catalogue, catalogue.imported(entries)))
        self.replan()

    def _view(self) -> dict:
        """What the server tells its members: every device with its addresses, the plan and the catalogue."""
        own = {"state": self.state(), "addresses": addresses(), "port": self.settings.peer_port}
        others = [
            {"state": p.state, "addresses": list(p.seen.addresses), "port": p.seen.port}
            for p in self.peers.values()
            if p.state
        ]
        return {
            "devices": [own, *others],
            "plan": {device: list(models) for device, models in self.plan.holds.items()},
            "homeless": list(self.plan.homeless),
            "catalogue": self.catalogue.export(),
        }

    def _server_round(self) -> None:
        silent = [device for device, peer in self.peers.items() if time.monotonic() - peer.heard > MISSES * POLL]
        for device in silent:
            del self.peers[device]
            log.info("device %s left", device)
        self.replan()

    async def _member_round(self) -> None:
        server = self.me.server
        seen = Seen(server["device"], tuple(server["addresses"]), server["port"])
        report = {"state": self.state(), "port": self.settings.peer_port}
        view = await self._call(seen, "POST", "/register", json=report)
        if view is None:
            for peer in self.peers.values():
                peer.misses += 1
                if peer.misses >= MISSES:
                    peer.state = None
            return
        self._keep(catalogue.imported(view["catalogue"]))
        self.peers = {
            entry["state"]["device"]: Peer(
                Seen(entry["state"]["device"], tuple(entry["addresses"]), entry["port"]), entry["state"]
            )
            for entry in view["devices"]
            if entry["state"]["device"] != self.me.device
        }
        holds = {device: tuple(models) for device, models in view["plan"].items()}
        self._take(Plan(holds, tuple(view["homeless"])))

    async def watch(self) -> None:
        psutil.cpu_percent(interval=None)
        while True:
            self.load = psutil.cpu_percent(interval=None)
            if self.me.role == "member":
                await self._member_round()
            else:
                self._reread()
                if self.me.role == "server":
                    self._server_round()
                else:
                    await self._mesh_round()
            await asyncio.sleep(POLL)

    # Model files.

    async def download(self, model: catalogue.Model) -> None:
        url, options = source(self.me, model, self.client_ssl)
        log.info("downloading %s (%.1f GB)", model.name, model.bytes / 1e9)
        try:
            await self.files.fetch(model, self.session, url, **options)
            log.info("%s is ready", model.name)
        except Downloading:
            pass
        except ClientResponseError as error:
            wait = PREPARING if error.status == 503 else RETRY
            self.waiting[model.name] = time.monotonic() + wait
            if error.status != 503:
                log.warning("download of %s failed, retrying in %d minutes: %s", model.name, wait // 60, error)
        except (ClientError, TimeoutError, OSError, ValueError) as error:
            self.waiting[model.name] = time.monotonic() + RETRY
            log.warning("download of %s failed, retrying in %d minutes: %s", model.name, RETRY // 60, error)

    async def fetch(self) -> None:
        """Downloads, one at a time, the models the plan gives this device."""
        while True:
            await asyncio.sleep(POLL)
            if not self.settings.download:
                continue
            for name in self.plan.holds.get(self.me.device, ()):
                model = self.catalogue.get(name)
                if model and not self.files.ready(model) and time.monotonic() >= self.waiting.get(name, 0):
                    await self.download(model)
                    break

    async def _mirror(self, model: catalogue.Model) -> None:
        self.mirroring.add(model.name)
        try:
            await self.download(model)
        finally:
            self.mirroring.discard(model.name)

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
                    "X-Gramscii-Network-Device": answered_by,
                },
            )
            await response.prepare(request)
            async for chunk in upstream.content.iter_any():
                await response.write(chunk)
            await response.write_eof()
            return response

    async def _serve_here(self, request: web.Request, model: catalogue.Model, body: bytes) -> web.StreamResponse:
        try:
            url = await self.servers.acquire(model)
        except Busy:
            return _error(503, f"{self.machine.name} has no free memory for {model.name} now", "busy")
        try:
            return await self._relay(request, f"{url}/v1/{request.match_info['tail']}", body, self.machine.name)
        finally:
            self.servers.release(model)

    def _lenders(self, model: catalogue.Model) -> list[Peer]:
        lenders = [p for p in self.peers.values() if p.state and p.state["lending"] and model.name in p.state["ready"]]
        return sorted(lenders, key=lambda p: (RANK[p.state["accelerator"]], p.state["active"], p.state["device"]))

    async def _request(self, request: web.Request) -> tuple[catalogue.Model | None, bytes, web.Response | None]:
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
                    {"id": model.name, "object": "model", "owned_by": "gramscii-network", "devices": where[model.name]}
                    for model in self.catalogue.models
                    if model.name in where
                ],
            }
        )

    async def network(self, request: web.Request) -> web.Response:
        names = {self.me.device: self.machine.name}
        names.update({p.state["device"]: p.state["name"] for p in self.peers.values() if p.state})
        return web.json_response(
            {
                "network": self.me.network,
                "role": self.me.role,
                "devices": [self.state()] + [p.state for p in self.peers.values() if p.state],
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

    async def peer_catalogue(self, request: web.Request) -> web.Response:
        return web.json_response(self.catalogue.export())

    async def register(self, request: web.Request) -> web.Response:
        data = await request.json()
        state = data["state"]
        device = state["device"]
        if state["network"] != self.me.network_id or device == self.me.device:
            return _error(400, "this registration is not for this network's server", "invalid_request_error")
        if device != identity.device_of(request.transport.get_extra_info("ssl_object").getpeercert()):
            log.warning(
                "a device registering from %s spoke for %s, which its certificate does not name", request.remote, device
            )
            return _error(403, "a device registers only as the device its certificate names", "forbidden")
        if device not in self.peers:
            log.info("device %s registered from %s", state["name"], request.remote)
        self.peers[device] = Peer(Seen(device, (request.remote,), int(data["port"])), state)
        self.replan()
        return web.json_response(self._view())

    async def mirror(self, request: web.Request) -> web.StreamResponse:
        model = self.catalogue.by_file(request.match_info["file"])
        if model is None:
            return _error(404, "the catalogue has no such file", "not_found")
        if self.files.ready(model):
            return web.FileResponse(self.files.path(model))
        if model.name not in self.mirroring:
            task = asyncio.get_running_loop().create_task(self._mirror(model))
            self.background.add(task)
            task.add_done_callback(self.background.discard)
        return _error(503, f"the server is still fetching {model.name}", "preparing")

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
        if self.me.role == "mesh":
            app.router.add_get("/catalogue", self.peer_catalogue)
        if self.me.role == "server":
            app.router.add_post("/register", self.register)
            app.router.add_get("/files/{file}", self.mirror)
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
    agent = Agent(me, settings, machine, files, servers)
    agent.session = ClientSession()
    runners = [
        await _site(agent.gateway_app(), "127.0.0.1", settings.gateway_port),
        await _site(agent.peer_app(), "0.0.0.0", settings.peer_port, me.context(server=True)),
    ]
    announcer = Announcer(SERVICE, me.device, settings.peer_port, {"network": me.network_id}, me.network_id, agent.seen)
    await announcer.start()
    tasks = [asyncio.create_task(job) for job in (agent.watch(), agent.fetch(), servers.reap())]
    kind = {"mesh": "without a server", "server": "as its server", "member": "with a server"}[me.role]
    log.info(
        "gramscii-network %s: %s is in network %s, %s; apps on this device use http://127.0.0.1:%d/v1",
        __version__,
        machine.name,
        me.network,
        kind,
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
