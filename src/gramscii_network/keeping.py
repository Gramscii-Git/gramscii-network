"""The model files a device keeps. It downloads those of its share, from the server for a member and from Hugging Face
otherwise; on the server it fetches the file a member asks for; and it deletes the files it holds for nothing, when
the disk is needed for its share or a day after it first saw their model removed."""

import json
import logging
import time
from typing import TYPE_CHECKING

from aiohttp import ClientConnectorError, ClientError, ClientResponseError, ClientSession, ConnectionTimeoutError

from . import catalogue, hardware, identity
from .backend import Downloading, Files

if TYPE_CHECKING:
    from .agent import Agent

log = logging.getLogger("gramscii-network")

RETRY = 600  # seconds before a failed download is tried again
PREPARING = 30  # seconds before asking again for a file the server is still fetching
GRACE = 86400  # seconds a removed model's file stays, so a model removed by mistake comes back without a download
SEEN = "removed.json"  # when this device first saw each removed model removed, kept across restarts


def sources(me: identity.Identity, model: catalogue.Model, client_ssl) -> list[tuple[str, dict]]:
    """Where this device downloads a model's file from, in the order to try: each address of the server for a member,
    Hugging Face otherwise."""
    if me.role != "member":
        return [(model.url, {})]
    server = me.server
    options = {"ssl": client_ssl, "server_hostname": identity.hostname(server["device"])}
    return [(f"https://{address}:{server['port']}/files/{model.sha256}", options) for address in server["addresses"]]


async def fetch(files: Files, model: catalogue.Model, session: ClientSession, places, progress=None) -> bool:
    """Downloads the model's file from the first of `places` that can be reached; False when none can."""
    for url, options in places:
        try:
            await files.fetch(model, session, url, progress, **options)
            return True
        except (ClientConnectorError, ConnectionTimeoutError):
            continue
    return False


class Keeper:
    def __init__(self, agent: "Agent"):
        self.agent = agent
        self.waiting: dict[str, float] = {}  # model name -> when its download may be tried again
        self.mirroring: set[str] = set()
        # sha256 of a removed model -> when this device first saw it removed, by its own clock, which runs on while it
        # sleeps or is off
        seen = agent.me.root / SEEN
        self.removed: dict[str, float] = json.loads(seen.read_text()) if seen.exists() else {}

    def prune(self) -> None:
        """Deletes the files of the models the catalogue removed that no model it has shares, GRACE after this device
        first saw them removed: the date a removal carries is the clock of whoever removed, and it may be early."""
        agent, now = self.agent, time.time()
        live = {model.sha256 for model in agent.catalogue.models}
        removed = {
            model.sha256: self.removed.get(model.sha256, now)
            for model in agent.catalogue.entries
            if model.removed and model.sha256 not in live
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
        needed = {item.sha256 for item in share if item} | {model.sha256}
        needed |= {server.model.sha256 for server in agent.servers.running.values()}
        live = {item.sha256 for item in agent.catalogue.models}
        names = {
            name for peer in agent.peers.values() if peer.state and peer.state["lends"] for name in peer.state["ready"]
        }
        elsewhere = {item.sha256 for item in agent.catalogue.models if item.name in names}
        spare = {
            item.sha256: item
            for item in agent.catalogue.entries
            if item.sha256 not in needed
            and (item.sha256 not in live or item.sha256 in elsewhere or not files.ready(item))
        }
        rest = model.bytes - files.size(model)
        for item in sorted(spare.values(), key=lambda item: (item.sha256 in live, -files.size(item))):
            if hardware.disk_free(files.root) - hardware.DISK_RESERVE >= rest:
                return True
            if not files.size(item) or files.downloading(item):
                continue
            files.delete(item)
            log.info("deleted the file of %s, which this device holds for nothing, for %s", item.name, model.name)
        return hardware.disk_free(files.root) - hardware.DISK_RESERVE >= rest

    async def download(self, model: catalogue.Model) -> None:
        agent = self.agent
        if not self.make_room(model):
            self.waiting[model.name] = time.monotonic() + RETRY
            log.warning("%s waits %d minutes for room on the disk", model.name, RETRY // 60)
            return
        log.info("downloading %s (%.1f GB)", model.name, model.bytes / 1e9)
        try:
            if not await fetch(agent.files, model, agent.session, sources(agent.me, model, agent.client_ssl)):
                self.waiting[model.name] = time.monotonic() + RETRY
                log.warning(
                    "download of %s failed, retrying in %d minutes: no address answers", model.name, RETRY // 60
                )
                return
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

    async def mirror(self, model: catalogue.Model) -> None:
        """On the server: fetches a model file a member asked for and the plan did not give the server."""
        self.mirroring.add(model.name)
        try:
            await self.download(model)
        finally:
            self.mirroring.discard(model.name)
