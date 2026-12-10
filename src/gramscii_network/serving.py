"""How this device answers a request for a model: from itself when it holds the model and has the memory for it,
otherwise, through the gateway, from a free device that holds it. A device that refuses before answering, because it
is busy, cannot load the model or no longer holds it, passes the request to the next one. The gateway listens on
127.0.0.1 only, for the apps of this device, and answers no page of a browser but this device's own; the requests of
other devices arrive through the peer door, which hands them to `lend`."""

import json
import logging
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from aiohttp import ClientConnectorError, ClientTimeout, ConnectionTimeoutError, web

from . import catalogue, identity
from .backend import CONNECT, Busy, Failed
from .peers import Peer
from .placement import RANK
from .reports import Once

if TYPE_CHECKING:
    from .agent import Agent

log = logging.getLogger("gramscii-network")


def error(status: int, message: str, kind: str) -> web.Response:
    """A refusal in the shape /v1 clients read."""
    return web.json_response({"error": {"message": message, "type": kind}}, status=status)


LOCAL = frozenset({"127.0.0.1", "localhost"})  # the host names under which this device's apps reach the gateway
# The path of a request for a model, after /v1/: words and slashes only, so it stays under /v1/ of llama-server.
TAIL = "{tail:[a-z0-9_-]+(?:/[a-z0-9_-]+)*}"
DECLINED = ("busy", "failed", "model_not_found")  # the refusals of `lend`, given before any work on the request


class Declined(Exception):
    """A device refused a request before answering it."""


def _refusal(body: bytes) -> str | None:
    try:
        return json.loads(body)["error"]["type"]
    except (ValueError, KeyError, TypeError):
        return None


class Serving:
    def __init__(self, agent: "Agent"):
        self.agent = agent
        self.foreign = Once("pages refused by the gateway")

    @web.middleware
    async def local(self, request: web.Request, handler) -> web.StreamResponse:
        """The gateway answers only this device: a page of a site, which a browser names in Origin, and a host name
        made to point here (DNS rebinding), which it names in Host, are refused."""
        origin = request.headers.get("Origin")
        if request.url.host not in LOCAL or (origin is not None and urlsplit(origin).hostname not in LOCAL):
            page = f"{origin or 'no origin'} as {request.host}"
            self.foreign.warn(f"the gateway refused a page of {page}: it answers only this device's apps")
            return error(403, "the gateway answers only this device's apps", "forbidden")
        return await handler(request)

    async def _relay(
        self, request: web.Request, url: str, body: bytes, answered_by: str, declinable: bool = False, **options
    ) -> web.StreamResponse:
        """The answer from `url`, streamed as it comes. With `declinable`, a refusal of `lend` raises Declined."""
        async with self.agent.session.post(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            timeout=ClientTimeout(total=None, sock_connect=CONNECT, sock_read=600),
            **options,
        ) as upstream:
            if declinable and upstream.status in (404, 503):
                refused = await upstream.read()
                if _refusal(refused) in DECLINED:
                    raise Declined(answered_by)
                return web.Response(status=upstream.status, body=refused, content_type=upstream.content_type)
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
        """The answer of this device's own llama-server; raises Busy when it has no memory for the model now, Failed
        when llama-server could not load it."""
        agent = self.agent
        url = await agent.servers.acquire(model)
        try:
            return await self._relay(request, f"{url}/v1/{request.match_info['tail']}", body, agent.machine.name)
        finally:
            agent.servers.release(model, url)

    def _lenders(self, model: catalogue.Model) -> list[Peer]:
        peers = self.agent.peers.values()
        lenders = [p for p in peers if p.state and p.state["lending"] and model.name in p.state["ready"]]
        return sorted(lenders, key=lambda p: (RANK[p.state["accelerator"]], p.state["active"], p.state["device"]))

    async def _request(self, request: web.Request) -> tuple[catalogue.Model | None, bytes, web.Response | None]:
        body = await request.read()
        try:
            name = (await request.json()).get("model")
        except ValueError:
            return None, body, error(400, "the body is not JSON", "invalid_request_error")
        model = self.agent.catalogue.get(name) if isinstance(name, str) else None
        if model is None:
            return None, body, error(404, f"the network's catalogue has no model {name!r}", "model_not_found")
        return model, body, None

    async def gateway(self, request: web.Request) -> web.StreamResponse:
        """A request of an app of this device."""
        return await self._answer(request, here=True)

    async def for_phone(self, request: web.Request) -> web.StreamResponse:
        """A request of a phone, through the phone door: a request of the network, which this device answers itself
        only while it lends."""
        return await self._answer(request, here=self.agent.lending())

    async def _answer(self, request: web.Request, here: bool) -> web.StreamResponse:
        model, body, refusal = await self._request(request)
        if refusal:
            return refusal
        if here and self.agent.files.ready(model):
            try:
                return await self._serve_here(request, model, body)
            except Busy:
                log.info("no free memory here for %s now: asking the network", model.name)
            except Failed as failure:
                log.warning("%s: asking the network", failure)
        for peer in self._lenders(model):
            for address in peer.seen.addresses:
                try:
                    return await self._relay(
                        request,
                        f"https://{address}:{peer.seen.port}/v1/{request.match_info['tail']}",
                        body,
                        peer.state["name"],
                        declinable=True,
                        ssl=self.agent.client_ssl,
                        server_hostname=identity.hostname(peer.seen.device),
                    )
                except (ClientConnectorError, ConnectionTimeoutError) as failure:
                    log.warning("%s did not answer at %s for %s: %s", peer.state["name"], address, model.name, failure)
                except Declined:
                    log.info("%s declined %s: asking the next device", peer.state["name"], model.name)
                    break
        return error(503, f"no free device on the network holds {model.name} now", "unavailable")

    async def lend(self, request: web.Request) -> web.StreamResponse:
        """A request from another device, through the peer door."""
        agent = self.agent
        model, body, refusal = await self._request(request)
        if refusal:
            return refusal
        if not agent.files.ready(model):
            return error(404, f"{agent.machine.name} does not hold {model.name}", "model_not_found")
        if not agent.lending():
            return error(503, f"{agent.machine.name} is busy with its owner's work", "busy")
        try:
            return await self._serve_here(request, model, body)
        except Busy:
            return error(503, f"{agent.machine.name} has no free memory for {model.name} now", "busy")
        except Failed as failure:
            log.warning("%s: the device that asked tries the next one", failure)
            return error(503, f"{agent.machine.name} could not load {model.name}", "failed")

    async def models(self, request: web.Request) -> web.Response:
        agent = self.agent
        where: dict[str, list[str]] = {name: [agent.machine.name] for name in agent.ready()}
        for peer in agent.peers.values():
            if peer.state and peer.state["lending"]:
                for name in peer.state["ready"]:
                    where.setdefault(name, []).append(peer.state["name"])
        return web.json_response(
            {
                "object": "list",
                "data": [
                    {"id": model.name, "object": "model", "owned_by": "gramscii-network", "devices": where[model.name]}
                    for model in agent.catalogue.models
                    if model.name in where
                ],
            }
        )

    async def network(self, request: web.Request) -> web.Response:
        agent = self.agent
        known = [peer.state for peer in agent.peers.values() if peer.state]
        away = agent.away()
        names = {agent.me.device: agent.machine.name} | {
            state["device"]: state["name"] for state in [*known, *away.values()]
        }
        return web.json_response(
            {
                "network": agent.me.network,
                "role": agent.me.role,
                "devices": [agent.state(), *known],
                "unreachable": sorted(device for device, peer in agent.peers.items() if not peer.state),
                "away": sorted(state["name"] for state in away.values()),
                "plan": [
                    {"device": device, "name": names.get(device, "?"), "models": list(models)}
                    for device, models in sorted(agent.plan.holds.items())
                ],
                "homeless": list(agent.plan.homeless),
                "phones": agent.phones.online(),
            }
        )

    def app(self) -> web.Application:
        """The gateway."""
        app = web.Application(client_max_size=64 << 20, middlewares=[self.local])
        app.router.add_get("/v1/models", self.models)
        app.router.add_post(f"/v1/{TAIL}", self.gateway)
        app.router.add_get("/network", self.network)
        return app
