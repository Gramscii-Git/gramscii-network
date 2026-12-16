"""The program every device runs. It learns what the other devices hold, keeps the models the plan gives it, and
opens two doors: the gateway, on 127.0.0.1 only, for the apps of this device (serving.py), and the peer door, over
TLS, for the other devices of the network (door.py).

Without a server ("mesh") every device reads every other, merges their catalogues and manifests and computes the
plan itself. In a network with a server, members register with the server every few seconds and receive from it the
other devices, the plan, the catalogue and the manifest; they download the model files from the server, which
fetches each file from Hugging Face once. Requests still go straight from the device that asks to the device that
answers."""

import asyncio
import contextlib
import errno
import logging
import signal
import time

import psutil
from aiohttp import ClientSession, web

from . import __version__, catalogue, hardware, identity, manifest, peers
from .backend import Files, Servers
from .desktop import Notifier
from .discovery import SERVICE, Announcer, Knocks, Seen, addresses
from .door import Door
from .keeping import Keeper
from .peers import Peer
from .phones import Phones
from .placement import Device, Plan, plan
from .reports import Once
from .serving import Serving
from .speed import Speed

log = logging.getLogger("gramscii-network")
_unread = Once("views of the server not read")
_left = Once("signs that this device was left out of a new network key")

POLL = 5  # seconds between two rounds of reading the network
MISSES = 3  # rounds without news after which a device counts as unreachable
AWAY = 1800  # seconds a device that left keeps its place in the plan, so a short sleep moves no model file
LEFT_OUT = 120  # seconds the others announce a new key before this device counts itself left out of it
BUSY_LOAD = 70  # percent of the processor, or of the accelerator, the owner takes above which "when-free" stops lending
FREE_LOAD = 50  # percent below which it lends again: between the two it keeps doing what it did
# Rounds this device's share of the plan stays the same before it downloads or deletes for it, and rounds a model
# being downloaded stays outside the share before its download stops: a plan made while the devices still disagree,
# just after a change of the catalogue or a start, moves no file.
STEADY = 3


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
        self.left_out_since: float | None = None  # when a device of this network first announced another key
        self.load = 0.0  # processor percent the owner's programs take, this device's llama-servers left out
        self.gpu_load = 0.0  # accelerator percent, as last read while no request of the network ran here
        self.free = True  # whether the owner leaves the device free, for "when-free"
        self.plan = Plan({}, ())
        self.steady = 0  # rounds in a row this device's share of the plan stayed the same
        self.addresses: list[str] = []  # this device's addresses when it last announced itself
        self.background: set[asyncio.Task] = set()
        self.client_ssl = me.context(server=False)
        self.session: ClientSession | None = None
        self.serving = Serving(self)
        self.keeper = Keeper(self)
        self.speed = Speed(me.root)
        self.door = Door(self)
        self.phones = Phones(self)
        self.announcer: Announcer | None = None
        self.knocks: Knocks | None = None
        self.knocking: dict[str, str] = {}  # knock id -> the name of a computer asking to join, as it says
        self.notifier = Notifier()
        self.keys = asyncio.Lock()
        self.refused = Once("devices not admitted")
        self.spoke = Once("devices that spoke for another")

    # What this device is and holds.

    def ready(self) -> list[str]:
        """The models this device can serve now: their files are here, its llama-server knows their options and they
        fit the memory it gives models."""
        return [
            model.name
            for model in self.catalogue.models
            if self.files.complete(model) and self.servers.runs(model) and model.memory <= self.servers.budget
        ]

    def options(self) -> frozenset[str]:
        """The options a catalogue may carry that this device's llama-server knows."""
        return catalogue.known(self.servers.options)

    def lending(self) -> bool:
        """Whether this device takes new requests from the network now. Requests it took always finish; a
        "when-free" device takes none while its owner keeps the processor or the accelerator busy."""
        if self.settings.lend == "never" or (self.me.root / "sharing.paused").exists():
            return False
        return self.settings.lend == "always" or self.free

    async def measure(self) -> None:
        """How busy the owner keeps this device: the processor without this device's llama-servers, the accelerator
        while none of them works for the network, and on NVIDIA the accelerator memory the owner's programs take."""
        ours = self.servers.cpu() / (psutil.cpu_count() or 1)
        self.load = max(0.0, psutil.cpu_percent(interval=None) - ours)
        busy, owner_memory = await asyncio.to_thread(hardware.gpu_use, self.machine.accelerator, self.servers.pids())
        self.servers.owner_memory = owner_memory
        if busy is not None and self.servers.active == 0:
            self.gpu_load = busy
        # It stops lending above BUSY_LOAD and lends again only below FREE_LOAD, so a load near either does not make
        # it take and refuse requests by turns.
        owner = max(self.load, self.gpu_load)
        if self.free and owner >= BUSY_LOAD:
            self.free = False
        elif not self.free and owner < FREE_LOAD:
            self.free = True

    def device(self) -> Device:
        return Device(
            self.me.device,
            self.machine.accelerator,
            hardware.memory_budget(self.machine, self.settings.max_memory),
            # The files of removed models count as room: they go first when the disk is needed (keeping.make_room).
            hardware.disk_budget(hardware.disk_free(self.files.root), self.files.held(self.catalogue.entries)),
            self.settings.lend != "never",
            frozenset(self.ready()),
            self.settings.download,
            self.options(),
            self.speed.figure(),
        )

    def state(self) -> dict:
        own = self.device()
        return {
            "device": self.me.device,
            "name": self.machine.name,
            "kind": "computer",
            "version": __version__,
            "llama": self.servers.version,
            "options": sorted(self.options()),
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
            "fetching": self.keeper.fetching(),
            "speed": own.speed,
            "rates": self.speed.rates(),
            "stalled": self.keeper.stalled(),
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
            self.left_out_since = None  # the new key came: the announcements under it were this network's own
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
        the server to new addresses, and keeps the ones it has when an announcement names none."""
        if self.me.role == "member":
            if seen is not None and seen.addresses and device == self.me.server["device"]:
                if list(seen.addresses) != self.me.server["addresses"]:
                    identity.remember_server(self.me, list(seen.addresses))
                    log.info("the server is now at %s", ", ".join(seen.addresses))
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

    def elsewhere(self, device: str) -> None:
        """A device this one's manifest admits announces the network under another key: the network got a new key
        this device was not given, as when it was revoked, or out of reach while another was."""
        if device != self.me.device and self.manifest.admits(device) and self.left_out_since is None:
            self.left_out_since = time.monotonic()

    def left_out(self) -> bool:
        """Whether the devices of this network have announced another key for LEFT_OUT seconds: the time a new key
        takes to reach a device that was not revoked has passed."""
        if any(peer.state for peer in self.peers.values()):
            # A device of this network still answers over TLS under this device's key: the announcements of another
            # key, which anyone on the local network can make, did not leave this device out.
            self.left_out_since = None
            return False
        since = self.left_out_since
        if since is None or time.monotonic() - since < LEFT_OUT:
            return False
        _left.warn(
            "the other devices of this network announce a new network key this device was not given: it was revoked,"
            " or out of reach when another device was. To take part again, move its folder"
            f" ({self.me.root}) aside and pair it anew with `gramscii-network join`."
        )
        return True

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

    def planned(self) -> list[Device]:
        """The devices the plan is made for: this one, and those with the same catalogue that answer or are away for a
        while."""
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
                        frozenset(state["options"]),
                        state["speed"],
                    )
                )
        return devices

    def replan(self) -> None:
        now = time.monotonic()
        for peer in self.peers.values():
            if peer.state:
                self.last[peer.state["device"]] = (peer.state, now)
        self._take(plan(self.planned(), self.catalogue.models))

    def _take(self, new: Plan) -> None:
        if new.holds.get(self.me.device) != self.plan.holds.get(self.me.device):
            log.info("this device keeps: %s", ", ".join(new.holds.get(self.me.device, ())) or "nothing")
            self.steady = 0
        self.plan = new

    def share(self) -> tuple[str, ...]:
        """The models the plan gives this device."""
        return self.plan.holds.get(self.me.device, ())

    async def _states(self, known: list[Peer]) -> list[dict | None]:
        """What each of `known` says of itself now, believed only for itself; None for those that do not answer, or
        whose state is not believed, each of which counts a miss."""
        answers = await asyncio.gather(*(self._call(peer.seen, "GET", "/state") for peer in known))
        states = []
        for peer, answer in zip(known, answers, strict=True):
            state = peers.believed(peer.seen.device, answer) if answer else None
            if state is not None and state["device"] != peer.seen.device:
                self.spoke.warn(
                    f"device {peer.seen.device} spoke for {state['device']}: not believed", peer.seen.device
                )
                state = None
            if state is None:
                peer.misses += 1
                if peer.misses >= MISSES:
                    peer.state = None
            states.append(state)
        return states

    async def _mesh_round(self) -> None:
        known = list(self.peers.values())
        for peer, state in zip(known, await self._states(known), strict=True):
            if state is None:
                continue
            if state["manifest"] != self.manifest.digest:
                entries = await self._call(peer.seen, "GET", "/manifest")
                if entries is not None:
                    self._take_manifest(entries, peer.seen.device)
            if not self._admitted(peer.seen.device):
                peer.state = None
                continue
            peer.state, peer.misses = state, 0
            # A guest holds no network key: it may not change the catalogue, so its copy is not taken.
            if state["catalogue"] != self.catalogue.digest and self.manifest.get(peer.seen.device).kind != "guest":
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
            "seeds": self.plan.seeds,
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
            # While the server does not answer, the members still reach each other: each asks the others it knew how
            # they are, and keeps the last plan the server made.
            known = list(self.peers.values())
            for peer, state in zip(known, await self._states(known), strict=True):
                if state is not None and self._admitted(peer.seen.device):
                    peer.state, peer.misses = state, 0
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
            seeds = dict(view["seeds"])
            named = [
                *holds,
                *(name for models in holds.values() for name in models),
                *homeless,
                *seeds,
                *seeds.values(),
            ]
            if not all(isinstance(name, str) for name in named):
                raise TypeError("a name in the plan")
            entries, admitted = list(view["catalogue"]), list(view["manifest"])
        except (KeyError, TypeError, AttributeError) as wrong:
            _unread.warn(f"the server's view is not read: {wrong!r} is missing or of another shape", server["device"])
            return
        self._keep(catalogue.imported(entries, server["device"]))
        self._take_manifest(admitted, server["device"])
        self.peers = {device: peer for device, peer in known.items() if self._admitted(device)}
        self._take(Plan(holds, homeless, seeds))

    async def follow(self) -> None:
        """When this device's addresses change, as a laptop moves to another network: it announces itself at the new
        ones, and opens its doors there when they are bound to its addresses or serve phones."""
        now = addresses(self.settings.subnets)
        if now == self.addresses:
            return
        if self.addresses:
            log.info("this device's addresses are now %s", ", ".join(now) or "none")
        self.addresses = now
        if self.settings.subnets:
            await self.door.open(self.hosts(), self.settings.peer_port)
        if self.me.invites and self.phones.runners:
            await self.phones.open(self.hosts(), self.settings.phone_port, self.settings.certificate_port)
        if self.announcer is not None:
            await self.announce()

    def hosts(self) -> tuple[str, ...]:
        """Where the doors listen: every address, or this device's addresses within the subnets the settings name."""
        if not self.settings.subnets:
            return ("0.0.0.0",)
        return tuple(addresses(self.settings.subnets)) or ("127.0.0.1",)

    async def watch(self) -> None:
        psutil.cpu_percent(interval=None)
        while True:
            await self.measure()
            await self.follow()
            await self._refresh()
            if self.me.role == "member":
                await self._member_round()
            elif self.me.role == "server":
                self._server_round()
            else:
                await self._mesh_round()
            self.steady += 1  # rounds since this device's share last changed: _take sets it back to 0
            self.left_out()
            self.keeper.prune()
            await asyncio.sleep(POLL)

    # Model files.

    def wanted(self) -> catalogue.Model | None:
        """The next model to download: the first of this device's share whose files are not all here, once the share
        has stayed the same for STEADY rounds."""
        if not self.settings.download or self.steady < STEADY:
            return None
        stalled = self.keeper.stalled()
        awaited, chosen = [], None
        for name in self.share():
            model = self.catalogue.get(name)
            if model and not self.files.complete(model) and name not in stalled:
                if self.keeper.waits_for_seed(model):
                    awaited.append(model)
                elif chosen is None:
                    chosen = model
        self.keeper.log_awaited(awaited)
        return chosen

    async def fetch(self) -> None:
        """Downloads, one at a time, the models the plan gives this device. A download whose model leaves the share
        for STEADY rounds stops; what it wrote stays, for a download that goes on from there."""
        while True:
            await asyncio.sleep(POLL)
            model = self.wanted()
            if model is None:
                continue
            job = asyncio.get_running_loop().create_task(self.keeper.download(model))
            try:
                outside = 0
                while not job.done():
                    await asyncio.wait({job}, timeout=POLL)
                    outside = 0 if model.name in self.share() else outside + 1
                    if not job.done() and outside >= STEADY:
                        log.info("%s is no longer this device's to keep: its download stops", model.name)
                        job.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await job
                        break
                else:
                    job.result()
            finally:
                job.cancel()

    def knocked(self, knock: str, name: str | None) -> None:
        """A computer on the wifi asks to join a network, or stopped asking. A device that can let it in, one that
        holds the network's key, tells its owner once for each knock: anyone on the wifi can knock, so nothing else
        follows from it, and the owner lets it in with `admit`, comparing six digits."""
        if name is None:
            self.knocking.pop(knock, None)
            return
        if knock in self.knocking:
            return
        self.knocking[knock] = name
        if not self.me.invites:
            return
        log.info("%r asks to join a network: `gramscii-network admit` lets it into this one", name)
        # The text starts with words of this program, never with the name anyone on the wifi chose.
        self.notifier.notify(f"Asking to join {self.me.network}: {name}. Run `gramscii-network admit` to let it in.")

    # Opening and closing.

    async def announce(self) -> None:
        """Announces this device on the wifi under the network's current id."""
        if self.announcer is not None:
            await self.announcer.stop()
        network = self.me.network_id
        self.announcer = Announcer(
            SERVICE,
            self.me.device,
            self.settings.peer_port,
            {"network": network},
            network,
            self.seen,
            self.settings.subnets,
            self.elsewhere,
        )
        await self.announcer.start()
        if self.knocks is not None:
            await self.knocks.stop()
        self.knocks = None
        if self.announcer.zeroconf is not None:
            self.knocks = Knocks(self.knocked)
            await self.knocks.start(self.announcer.zeroconf)

    async def close(self) -> None:
        for task in list(self.background):
            task.cancel()
        if self.knocks is not None:
            await self.knocks.stop()
        if self.announcer is not None:
            await self.announcer.stop()
        await self.door.close()
        await self.phones.close()


async def _site(app: web.Application, host: str, port: int) -> web.AppRunner:
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    await web.TCPSite(runner, host, port).start()
    return runner


@contextlib.contextmanager
def _port(name: str, port: int):
    """Stops the command, saying which setting to change, when another program holds a port this device opens."""
    try:
        yield
    except OSError as failure:
        if failure.errno != errno.EADDRINUSE:
            raise
        raise SystemExit(
            f"Port {port} is taken by another program, or by gramscii-network already running here: stop it, or"
            f" choose another {name} in settings.toml."
        ) from None


async def run(root) -> None:
    me = identity.load(root)
    settings = identity.settings(root)
    files = Files(root / "models")
    machine = hardware.detect()
    servers = Servers(
        files,
        hardware.memory_budget(machine, settings.max_memory),
        settings.llama_server,
        root / "logs",
        shared=machine.accelerator != "cuda",
        idle=settings.idle,
    )
    agent = Agent(me, settings, machine, files, servers)
    agent.session = ClientSession()
    try:
        agent.manifest = manifest.own(me)
    except ValueError as refusal:
        raise SystemExit(f"{str(refusal).capitalize()}.") from None
    agent.addresses = addresses(settings.subnets)
    with _port("gateway_port", settings.gateway_port):
        gateway = await _site(agent.serving.app(), "127.0.0.1", settings.gateway_port)
    with _port("peer_port", settings.peer_port):
        await agent.door.open(agent.hosts(), settings.peer_port)
    if me.invites:
        with _port("phone_port or certificate_port", settings.phone_port):
            await agent.phones.open(agent.hosts(), settings.phone_port, settings.certificate_port)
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
