"""How this device answers a request for a model: from itself when it holds the model, otherwise, through the
gateway, from a free device that does. The gateway listens on 127.0.0.1 only, for the apps of this device; the
requests of other devices arrive through the peer door, which hands them to `lend`."""

import logging
from typing import TYPE_CHECKING

from aiohttp import ClientConnectorError, ClientTimeout, web

from . import catalogue, identity
from .backend import Busy
from .peers import Peer
from .placement import RANK

if TYPE_CHECKING:
    from .agent import Agent

log = logging.getLogger("gramscii-network")


def error(status: int, message: str, kind: str) -> web.Response:
    """A refusal in the shape /v1 clients read."""
    return web.json_response({"error": {"message": message, "type": kind}}, status=status)


class Serving:
    def __init__(self, agent: "Agent"):
        self.agent = agent

    async def _relay(
        self, request: web.Request, url: str, body: bytes, answered_by: str, **options
    ) -> web.StreamResponse:
        async with self.agent.session.post(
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
        agent = self.agent
        try:
            url = await agent.servers.acquire(model)
        except Busy:
            return error(503, f"{agent.machine.name} has no free memory for {model.name} now", "busy")
        try:
            return await self._relay(request, f"{url}/v1/{request.match_info['tail']}", body, agent.machine.name)
        finally:
            agent.servers.release(model)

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
        model, body, refusal = await self._request(request)
        if refusal:
            return refusal
        if self.agent.files.ready(model):
            return await self._serve_here(request, model, body)
        for peer in self._lenders(model):
            for address in peer.seen.addresses:
                try:
                    return await self._relay(
                        request,
                        f"https://{address}:{peer.seen.port}/v1/{request.match_info['tail']}",
                        body,
                        peer.state["name"],
                        ssl=self.agent.client_ssl,
                        server_hostname=identity.hostname(peer.seen.device),
                    )
                except ClientConnectorError as failure:
                    log.warning("%s did not answer for %s: %s", peer.state["name"], model.name, failure)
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
        return await self._serve_here(request, model, body)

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
        names = {agent.me.device: agent.machine.name} | {state["device"]: state["name"] for state in known}
        return web.json_response(
            {
                "network": agent.me.network,
                "role": agent.me.role,
                "devices": [agent.state(), *known],
                "unreachable": sorted(device for device, peer in agent.peers.items() if not peer.state),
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
        app = web.Application(client_max_size=64 << 20)
        app.router.add_get("/v1/models", self.models)
        app.router.add_post("/v1/{tail:.+}", self.gateway)
        app.router.add_get("/network", self.network)
        return app
