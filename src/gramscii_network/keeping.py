"""The model files a device keeps. It downloads those of its share, from the server for a member and from Hugging Face
otherwise; on the server it fetches the file a member asks for; and it deletes the files it holds for nothing, when
the disk is needed for its share or a day after their model was removed."""

import datetime
import logging
import time
from typing import TYPE_CHECKING

from aiohttp import ClientError, ClientResponseError

from . import catalogue, hardware, identity
from .backend import Downloading

if TYPE_CHECKING:
    from .agent import Agent

log = logging.getLogger("gramscii-network")

RETRY = 600  # seconds before a failed download is tried again
PREPARING = 30  # seconds before asking again for a file the server is still fetching
GRACE = 86400  # seconds a removed model's file stays, so a model removed by mistake comes back without a download


def source(me: identity.Identity, model: catalogue.Model, client_ssl) -> tuple[str, dict]:
    """Where this device downloads a model's file from: the server for a member, Hugging Face otherwise."""
    if me.role != "member":
        return model.url, {}
    server = me.server
    return (
        f"https://{server['addresses'][0]}:{server['port']}/files/{model.sha256}",
        {"ssl": client_ssl, "server_hostname": identity.hostname(server["device"])},
    )


class Keeper:
    def __init__(self, agent: "Agent"):
        self.agent = agent
        self.waiting: dict[str, float] = {}  # model name -> when its download may be tried again
        self.mirroring: set[str] = set()

    def prune(self) -> None:
        """Deletes the files of the models the catalogue removed more than GRACE ago that no model it has shares."""
        agent = self.agent
        live = {model.sha256 for model in agent.catalogue.models}
        since = datetime.datetime.now(datetime.UTC) - datetime.timedelta(seconds=GRACE)
        removed = {model.sha256 for model in agent.catalogue.entries if model.removed and model.moment < since}
        for name in agent.files.prune(removed - live):
            log.info("deleted %s: its model was removed from the catalogue", name)

    def make_room(self, model: catalogue.Model) -> bool:
        """Deletes files this device holds for nothing until the disk has room for the rest of `model` beside what
        always stays free, and says whether it has: first those of removed models, then, largest first, those of models
        the plan gives other devices, a ready file only once another device holds that model ready, as this one may be
        the network's only copy. None that this device's share, a llama-server or a download holds."""
        agent, files = self.agent, self.agent.files
        share = {agent.catalogue.get(name) for name in agent.plan.holds.get(agent.me.device, ())}
        needed = {item.sha256 for item in share if item} | {model.sha256}
        needed |= {server.model.sha256 for server in agent.servers.running.values()}
        live = {item.sha256 for item in agent.catalogue.models}
        names = {name for peer in agent.peers.values() if peer.state for name in peer.state["ready"]}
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
        url, options = source(agent.me, model, agent.client_ssl)
        log.info("downloading %s (%.1f GB)", model.name, model.bytes / 1e9)
        try:
            await agent.files.fetch(model, agent.session, url, **options)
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
