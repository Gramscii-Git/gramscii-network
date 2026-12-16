"""The model files a device keeps. It downloads those of its share, from the server for a member, and otherwise from
the devices of the network that hold them before Hugging Face; on the server it fetches the file a member asks for;
and it deletes the files it holds for nothing, when the disk is needed for its share or a day after it first saw their
model removed."""

import json
import logging
import time
from typing import TYPE_CHECKING

from aiohttp import ClientConnectorError, ClientError, ClientResponseError, ClientSession, ConnectionTimeoutError

from . import catalogue, hardware, identity
from .backend import Downloading, Files
from .discovery import Seen

if TYPE_CHECKING:
    from .agent import Agent

log = logging.getLogger("gramscii-network")

RETRY = 600  # seconds before a failed download is tried again
SEED_WAIT = 900  # seconds a device waits for a model's seed at least
SEED_PACE = 5_000_000  # bytes a second a seed's download is waited for at, at most
PREPARING = 30  # seconds before asking again for a file the server is still fetching
GRACE = 86400  # seconds a removed model's file stays, so a model removed by mistake comes back without a download
SEEN = "removed.json"  # when this device first saw each removed model removed, kept across restarts


Place = tuple[str, dict, bool]  # a url, the options to reach it, and whether the next place is tried when it fails


def sources(
    me: identity.Identity, weights: catalogue.Weights, client_ssl, holders: tuple[Seen, ...] = ()
) -> list[Place]:
    """Where this device downloads a model file from, in the order to try: each address of the server for a member;
    otherwise each device of the network that holds the file, `holders`, then Hugging Face. The file's sha256 is
    checked whoever sends it."""
    if me.role == "member":
        server = me.server
        options = {"ssl": client_ssl, "server_hostname": identity.hostname(server["device"])}
        return [
            (f"https://{address}:{server['port']}/files/{weights.sha256}", options, False)
            for address in server["addresses"]
        ]
    near = [
        (
            f"https://{address}:{seen.port}/files/{weights.sha256}",
            {"ssl": client_ssl, "server_hostname": identity.hostname(seen.device)},
            True,
        )
        for seen in holders
        for address in seen.addresses
    ]
    return [*near, (weights.url, {}, False)]


def _sha256s(models) -> set[str]:
    return {weights.sha256 for model in models for weights in model.files}


async def fetch(
    files: Files, weights: catalogue.Weights, session: ClientSession, places: list[Place], progress=None
) -> str | None:
    """Downloads the file from the first of `places` that can be reached, and says which; None when none can. A
    place that may fail gives way to the next one whatever goes wrong, a file whose sha256 is not the catalogue's
    included."""
    for url, options, fallible in places:
        try:
            await files.fetch(weights, session, url, progress, **options)
            return url
        except (ClientConnectorError, ConnectionTimeoutError):
            continue
        except (ClientError, TimeoutError, ValueError) as failure:
            if not fallible:
                raise
            log.info("%s did not come from %s (%s): asking the next source", weights.file, url, failure)
    return None


def origin(url: str) -> str:
    """Where a file came from, as a log line says it."""
    if url.startswith(catalogue.HUB):
        return "Hugging Face"
    return f"the network, {url.split('/')[2]}"


class Keeper:
    def __init__(self, agent: "Agent"):
        self.agent = agent
        self.waiting: dict[str, float] = {}  # model name -> when its download may be tried again
        self.current: catalogue.Model | None = None  # the model downloading now
        self.awaited: set[str] = set()  # the models waiting for their seed, as last logged
        self.since: dict[str, float] = {}  # model -> when this device began waiting for its seed
        self.mirroring: set[str] = set()
        # sha256 of a removed model -> when this device first saw it removed, by its own clock, which runs on while it
        # sleeps or is off
        seen = agent.me.root / SEEN
        self.removed: dict[str, float] = json.loads(seen.read_text()) if seen.exists() else {}

    def prune(self) -> None:
        """Deletes the files of the models the catalogue removed that no model it has shares, GRACE after this device
        first saw them removed: the date a removal carries is the clock of whoever removed, and it may be early."""
        agent, now = self.agent, time.time()
        live = _sha256s(agent.catalogue.models)
        removed = {
            sha256: self.removed.get(sha256, now)
            for sha256 in _sha256s(model for model in agent.catalogue.entries if model.removed)
            if sha256 not in live
        }
        if removed != self.removed:
            identity.store(agent.me.root / SEEN, json.dumps(removed).encode(), secret=False)
        self.removed = removed
        gone = {sha256 for sha256, since in self.removed.items() if now - since >= GRACE}
        for name in agent.files.prune(gone):
            log.info("deleted %s: its model was removed from the catalogue", name)

    def make_room(self, model: catalogue.Model) -> bool:
        """Deletes files this device holds for nothing until the disk has room for the rest of `model` beside what
        always stays free, and says whether it has: first those of removed models, then, largest first, those of models
        the plan gives other devices, a ready file only once another device that lends holds that model ready, as this
        one may be the copy the network can use. None that this device's share, a llama-server or a download holds."""
        agent, files = self.agent, self.agent.files
        share = {agent.catalogue.get(name) for name in agent.plan.holds.get(agent.me.device, ())}
        needed = _sha256s([*(item for item in share if item), model])
        needed |= _sha256s(server.model for server in agent.servers.running.values())
        live = _sha256s(agent.catalogue.models)
        names = {
            name for peer in agent.peers.values() if peer.state and peer.state["lends"] for name in peer.state["ready"]
        }
        elsewhere = _sha256s(item for item in agent.catalogue.models if item.name in names)
        spare = {
            weights.sha256: weights
            for item in agent.catalogue.entries
            for weights in item.files
            if weights.sha256 not in needed
            and (weights.sha256 not in live or weights.sha256 in elsewhere or not files.ready(weights))
        }
        rest = sum(weights.bytes - files.size(weights) for weights in model.files)
        for weights in sorted(spare.values(), key=lambda weights: (weights.sha256 in live, -files.size(weights))):
            if hardware.disk_free(files.root) - hardware.DISK_RESERVE >= rest:
                return True
            if not files.size(weights) or files.downloading(weights):
                continue
            files.delete(weights)
            log.info("deleted %s, which this device holds for nothing, for %s", weights.file, model.name)
        return hardware.disk_free(files.root) - hardware.DISK_RESERVE >= rest

    def fetching(self) -> dict[str, int]:
        """The model downloading now, with the bytes of its files already here."""
        model = self.current
        return {model.name: sum(self.agent.files.size(weights) for weights in model.files)} if model else {}

    def stalled(self) -> list[str]:
        """The models whose download failed here and waits to be tried again: the devices waiting for this one to
        fetch them stop waiting."""
        now = time.monotonic()
        return sorted(name for name, until in self.waiting.items() if until > now)

    def waits_for_seed(self, model: catalogue.Model) -> bool:
        """Whether this device waits for the model's seed, the one device the plan has fetch it from the hub, to
        take it then from the network: so a model a whole office starts keeping at once leaves the hub once, not
        once for each device. It does not wait when a device that lends holds the file already, when it is the seed,
        when the seed's download failed or the seed holds the file without lending it now, or when the seed is not
        heard from: the plan then soon names another."""
        agent = self.agent
        seed = agent.plan.seeds.get(model.name)
        if agent.me.role == "member" or seed in (None, agent.me.device):
            return False
        if all(self.holders(weights) for weights in model.files):
            return False
        state = next((p.state for p in agent.peers.values() if p.state and p.state["device"] == seed), None)
        if state is None or model.name in state["stalled"] or model.name in state["ready"]:
            return False
        # However the seed says its download goes, it is not waited for beyond the time the file takes at 5 MB a
        # second, and 15 minutes at least: a seed that never finishes does not keep the others from the model.
        began = self.since.setdefault(model.name, time.monotonic())
        return time.monotonic() - began < max(SEED_WAIT, model.size / SEED_PACE)

    def log_awaited(self, models: list[catalogue.Model]) -> None:
        """Logs the models that start or stop waiting for their seed, once each time."""
        awaited = {model.name for model in models}
        for name in sorted(awaited - self.awaited):
            seed = self.agent.plan.seeds.get(name, "")
            log.info("%s waits for device %s to fetch it from Hugging Face, then comes from there", name, seed[:12])
        self.awaited = awaited

    async def download(self, model: catalogue.Model) -> None:
        self.current = model
        try:
            await self._download(model)
        finally:
            self.current = None

    async def _download(self, model: catalogue.Model) -> None:
        agent = self.agent
        if not self.make_room(model):
            self.waiting[model.name] = time.monotonic() + RETRY
            log.warning("%s waits %d minutes for room on the disk", model.name, RETRY // 60)
            return
        log.info("downloading %s (%.1f GB)", model.name, model.size / 1e9)
        try:
            came = set()
            for weights in model.files:
                places = sources(agent.me, weights, agent.client_ssl, self.holders(weights))
                if agent.files.ready(weights):
                    continue
                url = await fetch(agent.files, weights, agent.session, places)
                if url is not None:
                    came.add(origin(url))
                else:
                    self.waiting[model.name] = time.monotonic() + RETRY
                    log.warning(
                        "download of %s failed, retrying in %d minutes: no address answers", model.name, RETRY // 60
                    )
                    return
            log.info("%s is ready%s", model.name, f", from {' and '.join(sorted(came))}" if came else "")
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

    def holders(self, weights: catalogue.Weights) -> tuple[Seen, ...]:
        """The devices that lend now and hold the file ready, the least busy first: they give it faster than the hub,
        without going outside the network."""
        names = {model.name for model in self.agent.catalogue.models if weights in model.files}
        peers = [
            peer
            for peer in self.agent.peers.values()
            if peer.state and peer.state["lending"] and names & set(peer.state["ready"])
        ]
        return tuple(peer.seen for peer in sorted(peers, key=lambda peer: peer.state["active"]))

    async def mirror(self, model: catalogue.Model) -> None:
        """On the server: fetches a model file a member asked for and the plan did not give the server."""
        self.mirroring.add(model.name)
        try:
            await self.download(model)
        finally:
            self.mirroring.discard(model.name)
