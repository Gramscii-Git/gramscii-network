"""The device downloads its share from the selected source and frees disk space for the files it needs."""

import asyncio
import json
import logging
import time
from typing import TYPE_CHECKING

from aiohttp import ClientConnectorError, ClientError, ClientSession, ClientSSLError

from . import catalogue, hardware, identity
from .backend import Downloading, Files
from .discovery import Seen

if TYPE_CHECKING:
    from .agent import Agent

log = logging.getLogger("gramscii-network")

GRACE = 86400  # seconds a removed model's file stays, so a model removed by mistake comes back without a download
SEEN = "removed.json"  # when this device first saw each removed model removed, kept across restarts


Place = tuple[str, dict]


def sources(
    me: identity.Identity | None, weights: catalogue.Weights, client_ssl, holder: Seen | None = None
) -> list[Place]:
    """Addresses of a single source. Members always use their server and servers always use the hub."""
    if me and me.role == "member":
        server = me.server
        holder = Seen(server["device"], tuple(server["addresses"]), server["port"])
    elif me is None or me.role == "server" or holder is None:
        return [(weights.url, {})]
    options = {"ssl": client_ssl, "server_hostname": identity.hostname(holder.device)}
    return [(f"https://{address}:{holder.port}/files/{weights.sha256}", options) for address in holder.addresses]


def _sha256s(models) -> set[str]:
    return {weights.sha256 for model in models for weights in model.files}


async def fetch(
    files: Files, weights: catalogue.Weights, session: ClientSession, places: list[Place], progress=None
) -> str:
    """Only a connection failure can move a transfer to another address of the same source."""
    for url, options in places:
        try:
            await files.fetch(weights, session, url, progress, **options)
            return url
        except ClientSSLError:
            raise
        except ClientConnectorError as error:
            log.warning("cannot connect to %s: %s", url, error)
    raise ConnectionError(f"{weights.file}: no address of the selected source answers")


def origin(url: str) -> str:
    """Where a file came from, as a log line says it."""
    if url.startswith(catalogue.HUB):
        return "Hugging Face"
    return f"the network, {url.split('/')[2]}"


class Keeper:
    def __init__(self, agent: "Agent"):
        self.agent = agent
        self.failed: dict[str, catalogue.Model] = {}
        self.transfer = asyncio.Lock()
        self.current: catalogue.Model | None = None  # the model downloading now
        self.awaited: dict[str, str] = {}  # the models waiting for their seed, as last logged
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
        """A new catalogue entry or an explicit successful download clears a failure."""
        self.failed = {
            name: model
            for name, model in self.failed.items()
            if self.agent.catalogue.get(name) == model and not self.agent.files.complete(model)
        }
        return sorted(self.failed)

    def waits_for_seed(self, model: catalogue.Model) -> bool:
        """Only the seed fetches an absent file from the hub while the plan names it."""
        agent = self.agent
        seed = agent.plan.seeds.get(model.name)
        return (
            agent.me.role == "mesh"
            and seed is not None
            and seed != agent.me.device
            and any(not agent.files.ready(w) and not self.holders(w) for w in model.files)
        )

    def log_awaited(self, models: list[catalogue.Model]) -> None:
        """Logs the models that start or stop waiting for their seed, once each time."""
        awaited = {model.name: self.agent.plan.seeds[model.name] for model in models}
        for name, seed in awaited.items():
            if self.awaited.get(name) != seed:
                log.info("%s waits for device %s to share the file", name, seed[:12])
        self.awaited = awaited

    async def download(self, model: catalogue.Model) -> None:
        """The agent and the requests of server members share one transfer at a time."""
        async with self.transfer:
            if self.agent.files.complete(model) or model.name in self.stalled() or self.waits_for_seed(model):
                return
            self.current = model
            try:
                await self._download(model)
            except Downloading:
                log.info("%s is downloading in another process", model.name)
            except (ClientError, OSError, ValueError) as error:
                self.failed[model.name] = model
                log.warning(
                    "download of %s failed: %s. Check the source and disk, then run gramscii-network download %s",
                    model.name,
                    error,
                    model.name,
                )
            finally:
                self.current = None

    async def _download(self, model: catalogue.Model) -> None:
        agent = self.agent
        if not self.make_room(model):
            raise OSError("insufficient free disk space")
        log.info("downloading %s (%.1f GB)", model.name, model.size / 1e9)
        came = set()
        for weights in model.files:
            if agent.files.ready(weights):
                continue
            if self.waits_for_seed(model):
                return
            holders = self.holders(weights)
            places = sources(agent.me, weights, agent.client_ssl, holders[0] if holders else None)
            url = await fetch(agent.files, weights, agent.session, places)
            came.add(origin(url))
        log.info("%s is ready, from %s", model.name, ", ".join(sorted(came)))

    def holders(self, weights: catalogue.Weights) -> tuple[Seen, ...]:
        """The devices that lend now and hold the file ready, the least busy first: they give it faster than the hub,
        without going outside the network."""
        names = {model.name for model in self.agent.catalogue.models if weights in model.files}
        peers = [
            peer
            for peer in self.agent.peers.values()
            if peer.state and peer.state["lending"] and names & set(peer.state["ready"])
        ]
        return tuple(peer.seen for peer in sorted(peers, key=lambda peer: (peer.state["active"], peer.seen.device)))
