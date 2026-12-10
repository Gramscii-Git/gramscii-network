"""The program every device runs. It learns what the other devices hold, keeps the models the plan gives it, and
opens two doors: the gateway, on 127.0.0.1 only, for the apps of this device (serving.py), and the peer door, over
TLS, for the other devices of the network (door.py).

Without a server ("mesh") every device reads every other, merges their catalogues and manifests and computes the
plan itself. In a network with a server, members register with the server every few seconds and receive from it the
other devices, the plan, the catalogue and the manifest; they download the model files from the server, which
fetches each file from Hugging Face once. Requests still go straight from the device that asks to the device that
answers."""

import asyncio
import logging
import signal
import time

import psutil
from aiohttp import ClientError, ClientResponseError, ClientSession, web

from . import __version__, catalogue, hardware, identity, manifest, peers
from .backend import Downloading, Files, Servers
from .discovery import SERVICE, Announcer, Seen, addresses
from .door import Door
from .peers import Peer
from .phones import Phones
from .placement import Device, Plan, plan
from .reports import Once
from .serving import Serving

log = logging.getLogger("gramscii-network")
_unread = Once("views of the server not read")

POLL = 5  # seconds between two rounds of reading the network
MISSES = 3  # rounds without news after which a device counts as unreachable
AWAY = 1800  # seconds a device that left keeps its place in the plan, so a short sleep moves no model file
BUSY_LOAD = 70  # percent of the processor, or of the accelerator, the owner takes above which "when-free" stops lending
RETRY = 600  # seconds before a failed download is tried again
PREPARING = 30  # seconds before asking again for a file the server is still fetching


def source(me: identity.Identity, model: catalogue.Model, client_ssl) -> tuple[str, dict]:
    """Where this device downloads a model's file from: the server for a member, Hugging Face otherwise."""
    if me.role != "member":
        return model.url, {}
    server = me.server
    return (
        f"https://{server['addresses'][0]}:{server['port']}/files/{model.sha256}",
        {"ssl": client_ssl, "server_hostname": identity.hostname(server["device"])},
    )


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
        self.manifest = manifest.load(me.root)
        self.stamps = {name: self._stamp(name) for name in ("catalogue.json", "manifest.json", "network.pem")}
        self.peers: dict[str, Peer] = {}
        self.last: dict[str, tuple[dict, float]] = {}  # device -> its last state and when it gave it
        self.load = 0.0  # processor percent the owner's programs take, this device's llama-servers left out
        self.gpu_load = 0.0  # accelerator percent, as last read while no request of the network ran here
        self.plan = Plan({}, ())
        self.waiting: dict[str, float] = {}  # model name -> when its download may be tried again
        self.mirroring: set[str] = set()
        self.background: set[asyncio.Task] = set()
        self.client_ssl = me.context(server=False)
        self.session: ClientSession | None = None
        self.serving = Serving(self)
        self.door = Door(self)
        self.phones = Phones(self)
        self.announcer: Announcer | None = None
        self.keys = asyncio.Lock()
        self.refused = Once("devices not admitted")
        self.spoke = Once("devices that spoke for another")

    # What this device is and holds.

    def ready(self) -> list[str]:
        return [model.name for model in self.catalogue.models if self.files.ready(model)]

    def lending(self) -> bool:
        """Whether this device takes new requests from the network now. Requests it took always finish; a
        "when-free" device takes none while its owner keeps the processor or the accelerator busy."""
        if self.settings.lend == "never":
            return False
        return self.settings.lend == "always" or (self.load < BUSY_LOAD and self.gpu_load < BUSY_LOAD)

    async def measure(self) -> None:
        """How busy the owner keeps this device: the processor without this device's llama-servers, the accelerator
        while none of them works for the network, and on NVIDIA the accelerator memory the owner's programs take."""
        ours = self.servers.cpu() / (psutil.cpu_count() or 1)
        self.load = max(0.0, psutil.cpu_percent(interval=None) - ours)
        busy, owner_memory = await asyncio.to_thread(hardware.gpu_use, self.machine.accelerator, self.servers.pids())
        self.servers.owner_memory = owner_memory
        if busy is not None and self.servers.active == 0:
            self.gpu_load = busy

    def device(self) -> Device:
        return Device(
            self.me.device,
            self.machine.accelerator,
            hardware.memory_budget(self.machine, self.settings.max_memory),
            hardware.disk_budget(hardware.disk_free(self.files.root), self.files.held(self.catalogue.models)),
            self.settings.lend != "never",
            frozenset(self.ready()),
            self.settings.download,
        )

    def state(self) -> dict:
        own = self.device()
        return {
            "device": self.me.device,
            "name": self.machine.name,
            "kind": "computer",
            "version": __version__,
            "protocol": peers.PROTOCOL,
            "network": self.me.network_id,
            "catalogue": self.catalogue.digest,
            "manifest": self.manifest.digest,
            "accelerator": own.accelerator,
            "memory": own.memory,
            "disk": own.disk,
            "lends": own.lends,
            "ready": self.ready(),
            "downloads": own.downloads,
            "lending": self.lending(),
            "active": self.servers.active,
        }

    # The catalogue, the manifest and the network's key, as files other processes write too.

    def _stamp(self, name: str) -> int:
        path = self.me.root / name
        return path.stat().st_mtime_ns if path.exists() else 0

    def _keep(self, new: catalogue.Catalogue) -> None:
        if new.digest != self.catalogue.digest:
            self.catalogue = new
            catalogue.save(self.me.root, new)
            log.info("catalogue: %s", ", ".join(model.name for model in new.models) or "empty")
        self.stamps["catalogue.json"] = self._stamp("catalogue.json")

    def reread_manifest(self) -> None:
        stamp = self._stamp("manifest.json")
        if stamp != self.stamps["manifest.json"]:
            held = manifest.load(self.me.root)
            self._log_changes(self.manifest, held)
            self.manifest = held
            self.stamps["manifest.json"] = stamp

    def _take_manifest(self, entries: list[dict], who: str) -> None:
        """Merges the entries another device, `who`, passed on, when they add anything."""
        received = manifest.verified((self.me.root / "network.pem").read_bytes(), entries, who)
        if manifest.merge(self.manifest, received).digest == self.manifest.digest:
            return
        held = manifest.receive(self.me.root, entries, who)
        self._log_changes(self.manifest, held)
        self.manifest = held
        self.stamps["manifest.json"] = self._stamp("manifest.json")

    def _log_changes(self, before: manifest.Manifest, after: manifest.Manifest) -> None:
        for entry in after.entries:
            old = before.get(entry.device)
            if entry.revoked is None and old is None:
                log.info("manifest: %s %s [%s] admitted", entry.kind, entry.name, entry.device)
            elif entry.revoked is not None and (old is None or old.revoked is None):
                log.info("manifest: %s %s [%s] revoked", entry.kind, entry.name, entry.device)

    async def _refresh(self) -> None:
        """Takes in what other processes wrote while the agent runs: `add` and `remove` to the catalogue, `invite`
        and `revoke` to the manifest, and a new network key."""
        await self.rekeyed()
        self.reread_manifest()
        if self._stamp("catalogue.json") != self.stamps["catalogue.json"]:
            self._keep(catalogue.merge(self.catalogue, catalogue.load(self.me.root)))

    async def rekeyed(self) -> None:
        """When the network's key has changed (manifest.install): new TLS contexts, the door reopened with them and
        the new network announced."""
        async with self.keys:
            stamp = self._stamp("network.pem")
            if stamp == self.stamps["network.pem"]:
                return
            self.stamps["network.pem"] = stamp
            self.client_ssl = self.me.context(server=False)
            self.reread_manifest()
            await self.door.reopen()
            if self.announcer is not None:
                await self.announce()
            log.info("the network has a new key: this device's door reopened with it")

    def later(self, job) -> None:
        """Runs `job` in the background; `close` cancels it."""
        task = asyncio.get_running_loop().create_task(job)
        self.background.add(task)
        task.add_done_callback(self.background.discard)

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
        return await peers.call(self.session, self.client_ssl, seen, method, path, **options)

    def away(self) -> dict[str, dict]:
        """The devices that left less than AWAY seconds ago, with the last state each gave: they keep their place in
        the plan, though nothing is asked of them."""
        now = time.monotonic()
        self.last = {device: last for device, last in self.last.items() if now - last[1] < AWAY}
        live = {device for device, peer in self.peers.items() if peer.state}
        return {
            device: state
            for device, (state, _) in self.last.items()
            if device not in live and self.manifest.admits(device)
        }

    def replan(self) -> None:
        now = time.monotonic()
        for peer in self.peers.values():
            if peer.state:
                self.last[peer.state["device"]] = (peer.state, now)
        devices = [self.device()]
        for state in [*(peer.state for peer in self.peers.values() if peer.state), *self.away().values()]:
            if state["catalogue"] == self.catalogue.digest:
                devices.append(
                    Device(
                        state["device"],
                        state["accelerator"],
                        state["memory"],
                        state["disk"],
                        state["lends"],
                        frozenset(state["ready"]),
                        state["downloads"],
                    )
                )
        self._take(plan(devices, self.catalogue.models))

    def _take(self, new: Plan) -> None:
        if new.holds.get(self.me.device) != self.plan.holds.get(self.me.device):
            log.info("this device keeps: %s", ", ".join(new.holds.get(self.me.device, ())) or "nothing")
        self.plan = new

    async def _mesh_round(self) -> None:
        known = list(self.peers.values())
        answers = await asyncio.gather(*(self._call(peer.seen, "GET", "/state") for peer in known))
        states = [
            peers.believed(peer.seen.device, answer) if answer else None
            for peer, answer in zip(known, answers, strict=True)
        ]
        for peer, state in zip(known, states, strict=True):
            if state is None:
                peer.misses += 1
                if peer.misses >= MISSES:
                    peer.state = None
                continue
            if state["device"] != peer.seen.device:
                self.spoke.warn(
                    f"device {peer.seen.device} spoke for {state['device']}: not believed", peer.seen.device
                )
                peer.misses += 1
                if peer.misses >= MISSES:
                    peer.state = None
                continue
            if state["manifest"] != self.manifest.digest:
                entries = await self._call(peer.seen, "GET", "/manifest")
                if entries is not None:
                    self._take_manifest(entries, peer.seen.device)
            if not self._admitted(peer.seen.device):
                peer.state = None
                continue
            peer.state, peer.misses = state, 0
            if state["catalogue"] != self.catalogue.digest:
                entries = await self._call(peer.seen, "GET", "/catalogue")
                if entries is not None:
                    self._keep(catalogue.merge(self.catalogue, catalogue.imported(entries, peer.seen.device)))
        self.replan()

    def _admitted(self, device: str) -> bool:
        if self.manifest.admits(device):
            return True
        self.refused.warn(f"device {device} is not admitted by the manifest: it is neither asked nor answered")
        return False

    def view(self) -> dict:
        """What the server tells its members: every device with its addresses, the plan, the catalogue and the
        manifest."""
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
            "manifest": self.manifest.export(),
        }

    def _server_round(self) -> None:
        silent = [device for device, peer in self.peers.items() if time.monotonic() - peer.heard > MISSES * POLL]
        for device in silent:
            del self.peers[device]
            log.info("device %s left", device)
        for device in [device for device in self.peers if not self._admitted(device)]:
            del self.peers[device]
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
        try:
            known = {}
            for entry in view["devices"]:
                state = peers.believed(server["device"], entry["state"])
                if state and state["device"] != self.me.device:
                    addresses, port = tuple(entry["addresses"]), entry["port"]
                    if not all(isinstance(address, str) for address in addresses) or not isinstance(port, int):
                        raise TypeError(f"the address of {state['device']}")
                    known[state["device"]] = Peer(Seen(state["device"], addresses, port), state)
            holds = {device: tuple(models) for device, models in view["plan"].items()}
            homeless = tuple(view["homeless"])
            entries, admitted = list(view["catalogue"]), list(view["manifest"])
        except (KeyError, TypeError, AttributeError) as wrong:
            _unread.warn(f"the server's view is not read: {wrong!r} is missing or of another shape", server["device"])
            return
        self._keep(catalogue.imported(entries, server["device"]))
        self._take_manifest(admitted, server["device"])
        self.peers = {device: peer for device, peer in known.items() if self._admitted(device)}
        self._take(Plan(holds, homeless))

    async def watch(self) -> None:
        psutil.cpu_percent(interval=None)
        while True:
            await self.measure()
            await self._refresh()
            if self.me.role == "member":
                await self._member_round()
            elif self.me.role == "server":
                self._server_round()
            else:
                await self._mesh_round()
            self.prune()
            await asyncio.sleep(POLL)

    # Model files.

    def prune(self) -> None:
        """Deletes the files of the models the catalogue removed."""
        live = {model.sha256 for model in self.catalogue.models}
        removed = {model.sha256 for model in self.catalogue.entries if model.removed}
        for name in self.files.prune(live, removed):
            log.info("deleted %s: no model of the catalogue has it", name)

    def make_room(self, model: catalogue.Model) -> None:
        """Deletes, largest first, the files and unfinished downloads of models outside this device's share that no
        llama-server and no download holds, until the disk has room for the rest of `model` beside what always stays
        free: the disk budget counts them as room."""
        share = {self.catalogue.get(name) for name in self.plan.holds.get(self.me.device, ())}
        needed = {item.sha256 for item in share if item} | {model.sha256}
        needed |= {server.model.sha256 for server in self.servers.running.values()}
        spare = {item.sha256: item for item in self.catalogue.models if item.sha256 not in needed}
        rest = model.bytes - self.files.size(model)
        for item in sorted(spare.values(), key=self.files.size, reverse=True):
            if hardware.disk_free(self.files.root) - hardware.DISK_RESERVE >= rest:
                return
            if not self.files.size(item) or self.files.downloading(item):
                continue
            self.files.delete(item)
            log.info("deleted the file of %s, which the plan gives another device, for %s", item.name, model.name)

    async def download(self, model: catalogue.Model) -> None:
        self.make_room(model)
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

    async def mirror(self, model: catalogue.Model) -> None:
        """On the server: fetches a model file a member asked for and the plan did not give the server."""
        self.mirroring.add(model.name)
        try:
            await self.download(model)
        finally:
            self.mirroring.discard(model.name)

    # Opening and closing.

    async def announce(self) -> None:
        """Announces this device on the wifi under the network's current id."""
        if self.announcer is not None:
            await self.announcer.stop()
        network = self.me.network_id
        self.announcer = Announcer(
            SERVICE, self.me.device, self.settings.peer_port, {"network": network}, network, self.seen
        )
        await self.announcer.start()

    async def close(self) -> None:
        for task in list(self.background):
            task.cancel()
        if self.announcer is not None:
            await self.announcer.stop()
        await self.door.close()
        await self.phones.close()


async def _site(app: web.Application, host: str, port: int) -> web.AppRunner:
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    await web.TCPSite(runner, host, port).start()
    return runner


async def run(root) -> None:
    me = identity.load(root)
    settings = identity.settings(root)
    files = Files(root / "models")
    machine = hardware.detect()
    servers = Servers(files, hardware.memory_budget(machine, settings.max_memory), settings.llama_server, root / "logs")
    agent = Agent(me, settings, machine, files, servers)
    agent.session = ClientSession()
    try:
        agent.manifest = manifest.own(me)
    except ValueError as refusal:
        raise SystemExit(f"{str(refusal).capitalize()}.") from None
    gateway = await _site(agent.serving.app(), "127.0.0.1", settings.gateway_port)
    await agent.door.open("0.0.0.0", settings.peer_port)
    if me.invites:
        await agent.phones.open("0.0.0.0", settings.phone_port, settings.certificate_port)
        if not agent.phones.built():
            log.warning("the phone app is not built, so phones get an error: run web/build.sh, or install the package")
    await agent.announce()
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
    stopping = asyncio.create_task(stop.wait())
    done, _ = await asyncio.wait([stopping, *tasks], return_when=asyncio.FIRST_COMPLETED)
    for task in [stopping, *tasks]:
        task.cancel()
    await agent.close()
    await servers.close()
    await gateway.cleanup()
    await agent.session.close()
    # The jobs run for ever: one that ended failed, and a device that no longer reads the network must not stay up.
    failed = [task for task in done if task is not stopping]
    if failed:
        error = failed[0].exception()
        log.error("gramscii-network stopped", exc_info=error)
        raise SystemExit(f"gramscii-network stopped because of an error: {error!r}")
