"""How this device answers a request for a model: from a device that holds the model and has a slot free for it,
this device first when it holds it, otherwise, through the gateway, the best free device; the device that answered a
conversation last comes before them all, since its llama-server still holds that conversation's prompt. When every
copy's slots are taken, the request waits in the first that takes it. A device that refuses before answering, because
it is busy, cannot load the model or no longer holds it, passes the request to the next one; when the devices that
hold the model are busy, the request waits a while before it is refused. The gateway listens on 127.0.0.1 only, for
the apps of this device, and answers no page of a browser but this device's own; the requests of other devices arrive
through the peer door, which hands them to `lend`. The gateway also says what the plan would become with another
catalogue, for `add --plan` and `remove --plan`."""

import asyncio
import contextlib
import hashlib
import json
import logging
import time
from collections import OrderedDict
from dataclasses import asdict
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from aiohttp import ClientError, ClientTimeout, web

from . import catalogue, identity
from .backend import CONNECT, Busy, Failed, Full
from .ledger import Ledger, Tokens
from .peers import Peer
from .placement import plan
from .reports import Once, contained
from .speed import pace, step

if TYPE_CHECKING:
    from .agent import Agent

log = logging.getLogger("gramscii-network")


def error(status: int, message: str, kind: str, retry: int | None = None) -> web.Response:
    """A refusal in the shape /v1 clients read; `retry`, the seconds after which asking again may be answered."""
    headers = {} if retry is None else {"Retry-After": str(retry)}
    return web.json_response({"error": {"message": message, "type": kind}}, status=status, headers=headers)


LOCAL = frozenset({"127.0.0.1", "localhost"})  # the host names under which this device's apps reach the gateway
# The path of a request for a model, after /v1/: words and slashes only, so it stays under /v1/ of llama-server.
TAIL = "{tail:[a-z0-9_-]+(?:/[a-z0-9_-]+)*}"
DECLINED = ("busy", "full", "failed", "model_not_found")  # the refusals of `lend`, given before any work on the request
QUEUE = "X-Gramscii-Network-Queue"  # "no": the asking device takes a "full" refusal rather than a place in the queue
WAIT = 30  # seconds a request waits for the busy devices that hold its model before the gateway refuses it
PAUSE = 1  # seconds before asking them again, doubled after each round up to LONGEST_PAUSE: each round sends the body
LONGEST_PAUSE = 8
REMEMBERED = 4096  # the conversations whose last device the gateway remembers
AFFINITY = "X-Session-Affinity"  # the header in which an app may name a conversation, as Pi does
DEVICE = web.RequestKey("device", str)  # the admitted device a request through the peer door comes from
NEAR = 3  # seconds to reach another device at one of its addresses: on the same network it answers well within them
SHUNNED = 30  # seconds a device that could not be reached is asked after every other one
FASTER = 2  # steps that double a device is faster than this one by, to be asked before this one (speed.py)
# The event that ends a streamed answer cut off once it began, as the OpenAI format streams an error.
CUT = (
    b'data: {"error": {"message": "the answer was cut off: the device answering stopped before its end",'
    b' "type": "server_error", "code": "answer_cut"}}\n\n'
)


class Declined(Exception):
    """A device refused a request before answering it, or could not be reached: `kind` says which."""

    def __init__(self, kind: str):
        super().__init__(kind)
        self.kind = kind


class Unanswered(Exception):
    """The connection to a llama-server or a device failed before any of its answer came: another may answer."""


def _refusal(body: bytes) -> str | None:
    try:
        return json.loads(body)["error"]["type"]
    except (ValueError, KeyError, TypeError):
        return None


def _conversation(model: str, data: dict, named: str | None) -> str | None:
    """What names a conversation in each of its requests, with the model: the key its app gives it, as
    `prompt_cache_key` in the body or `named` in the X-Session-Affinity header; else its messages up to the first of
    the user, which every later request repeats. None for a request of no conversation."""
    key = data.get("prompt_cache_key")
    key = key if isinstance(key, str) and key else named
    if key:
        opening = ["key", key]
    else:
        messages = data.get("messages")
        if not isinstance(messages, list):
            return None
        users = [i for i, message in enumerate(messages) if isinstance(message, dict) and message.get("role") == "user"]
        if not users:
            return None
        opening = messages[: users[0] + 1]
    return hashlib.sha256(json.dumps([model, opening], sort_keys=True).encode()).hexdigest()


class Serving:
    def __init__(self, agent: "Agent"):
        self.agent = agent
        self.foreign = Once("pages refused by the gateway")
        self.recent: OrderedDict[str, str] = OrderedDict()  # conversation -> the device that answered it last
        self.ledger = Ledger()
        self.shunned: dict[str, float] = {}  # device -> when it last could not be reached
        self.cut = Once("answers cut off")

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
        self,
        request: web.Request,
        url: str,
        body: bytes,
        answered_by: str,
        tokens: Tokens,
        declinable: bool = False,
        queue: bool = True,
        **options,
    ) -> web.StreamResponse:
        """The answer from `url`, streamed as it comes, its token counts read into `tokens`. With `declinable`, a
        refusal of `lend` raises Declined. A connection that fails before any of the answer came raises Unanswered;
        one that fails after is logged, and the app gets the answer cut where it stopped."""
        response: web.StreamResponse | None = None
        try:
            async with self.agent.session.post(
                url,
                data=body,
                headers={"Content-Type": "application/json", **({} if queue else {QUEUE: "no"})},
                timeout=ClientTimeout(
                    # Another device's address is given NEAR seconds, this device's own llama-server CONNECT.
                    total=None,
                    sock_connect=NEAR if declinable else CONNECT,
                    sock_read=self.agent.settings.answer,
                ),
                **options,
            ) as upstream:
                if declinable and upstream.status in (404, 503):
                    refused = await upstream.read()
                    if (kind := _refusal(refused)) in DECLINED:
                        raise Declined(kind)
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
                    tokens.feed(chunk)
                    await response.write(chunk)
                await response.write_eof()
                return response
        except (ClientError, TimeoutError, OSError) as failure:
            if response is None or not response.prepared:
                raise Unanswered(str(failure) or type(failure).__name__) from None
            self.cut.warn(f"the answer of {answered_by} was cut off: {failure!r}", None)
            if response.content_type == "text/event-stream":
                # The app learns the answer is not whole: clients of the OpenAI format raise an error on this event,
                # where a stream that only stops would pass for a whole answer. The blank line first ends the event the
                # cut left half sent.
                with contextlib.suppress(ConnectionError, RuntimeError):
                    await response.write(b"\n\n" + CUT)
                    await response.write_eof()
            return response

    async def _serve_here(
        self, request: web.Request, model: catalogue.Model, body: bytes, queue: bool, tokens: Tokens
    ) -> web.StreamResponse:
        """The answer of this device's own llama-server; raises Busy when it has no memory for the model now, Full
        when its slots are taken and the request may not `queue`, Failed when llama-server could not load it."""
        agent = self.agent
        url = await agent.servers.acquire(model, queue)
        try:
            tail = request.match_info["tail"]
            response = await self._relay(request, f"{url}/v1/{tail}", body, agent.machine.name, tokens)
            agent.speed.observe(model, tokens.pace, tokens.written)
            return response
        finally:
            agent.servers.release(model, url)

    def _pace(self, model: catalogue.Model, state: dict) -> int:
        """How fast a device writes the model, in steps that double (speed.py)."""
        return step(pace(model, state["speed"], state["rates"], state["accelerator"]))

    def _lenders(self, model: catalogue.Model) -> list[Peer]:
        """The free devices that hold the model, best first: those that could not be reached a moment ago last, then
        the fastest with it, then the least busy."""
        now = time.monotonic()
        peers = self.agent.peers.values()
        asks = self.agent.settings.asks
        lenders = [
            p
            for p in peers
            if p.state
            and p.state["lending"]
            and model.name in p.state["ready"]
            and asks(p.state["device"], p.state["name"])
        ]
        return sorted(
            lenders,
            key=lambda p: (
                now - self.shunned.get(p.seen.device, -SHUNNED) < SHUNNED,
                -self._pace(model, p.state),
                p.state["active"],
                p.state["device"],
            ),
        )

    def _holders(self, model: catalogue.Model, here: bool, last: str | None) -> list[tuple[str, Peer | None]]:
        """The devices to ask, with the peer each is (None for this device): this device when it may answer and holds
        the model, then the free devices that hold it, best first; `last`, which answered the conversation last,
        before them all. A device FASTER steps faster than this one with the model goes before it: the request then
        leaves this device, for an answer at least about four times as fast."""
        agent = self.agent
        lenders = [(peer.seen.device, peer) for peer in self._lenders(model)]
        if not (here and model.name in agent.ready()):
            holders = lenders
        else:
            mine = step(pace(model, agent.speed.figure(), agent.speed.rates(), agent.machine.accelerator))
            now = time.monotonic()
            faster = [
                (device, peer)
                for device, peer in lenders
                if self._pace(model, peer.state) >= mine + FASTER
                and now - self.shunned.get(device, -SHUNNED) >= SHUNNED
            ]
            holders = [*faster, (agent.me.device, None), *(holder for holder in lenders if holder not in faster)]
        return sorted(holders, key=lambda holder: holder[0] != last)

    def _resting(self, model: catalogue.Model, here: bool) -> bool:
        """Whether a device that lends and holds the model ready does not lend it now, as its owner keeps it busy: it
        may lend again within the wait. This device is one when it may not answer."""
        agent = self.agent
        if not here and agent.settings.lend != "never" and model.name in agent.ready():
            return True
        asks = agent.settings.asks
        return any(
            p.state
            and p.state["lends"]
            and not p.state["lending"]
            and model.name in p.state["ready"]
            and asks(p.state["device"], p.state["name"])
            for p in agent.peers.values()
        )

    async def _ask(
        self,
        request: web.Request,
        model: catalogue.Model,
        body: bytes,
        peer: Peer | None,
        queue: bool,
        tokens: Tokens,
    ) -> web.StreamResponse:
        """The answer of `peer`, of this device when None; raises Declined when it refuses before answering or no
        address of it can be reached."""
        if peer is None:
            try:
                return await self._serve_here(request, model, body, queue, tokens)
            except Full:
                raise Declined("full") from None
            except Busy:
                raise Declined("busy") from None
            except (Failed, Unanswered) as failure:
                log.warning("%s: asking the network", failure)
                raise Declined("failed") from None
        for address in peer.seen.addresses:
            try:
                return await self._relay(
                    request,
                    f"https://{address}:{peer.seen.port}/v1/{request.match_info['tail']}",
                    body,
                    peer.state["name"],
                    tokens,
                    declinable=True,
                    queue=queue,
                    ssl=self.agent.client_ssl,
                    server_hostname=identity.hostname(peer.seen.device),
                )
            except Unanswered as failure:
                log.warning("%s did not answer at %s for %s: %s", peer.state["name"], address, model.name, failure)
            except Declined as refusal:
                if refusal.kind in ("failed", "model_not_found"):
                    log.info(
                        "%s declined %s (%s): asking the next device", peer.state["name"], model.name, refusal.kind
                    )
                raise
        self.shunned[peer.seen.device] = time.monotonic()
        raise Declined("unreachable")

    def _remember(self, conversation: str | None, device: str) -> None:
        if conversation is not None:
            self.recent[conversation] = device
            self.recent.move_to_end(conversation)
            while len(self.recent) > REMEMBERED:
                self.recent.popitem(last=False)

    async def _request(self, request: web.Request) -> tuple[catalogue.Model, bytes, dict] | web.Response:
        """The model a request asks, its body and the body read; a refusal when it names no model of the catalogue."""
        body = await request.read()
        try:
            data = json.loads(body)
        except ValueError:
            return error(400, "the body is not JSON", "invalid_request_error")
        if not isinstance(data, dict):
            return error(400, "the body is not a JSON object", "invalid_request_error")
        name = data.get("model")
        model = self.agent.catalogue.get(name) if isinstance(name, str) else None
        if model is None:
            return error(404, f"the network's catalogue has no model {name!r}", "model_not_found")
        return model, body, data

    async def gateway(self, request: web.Request) -> web.StreamResponse:
        """A request of an app of this device."""
        return await self._answer(request, here=True)

    async def for_phone(self, request: web.Request) -> web.StreamResponse:
        """A request of a phone, through the phone door: a request of the network, which this device answers itself
        only while it lends."""
        return await self._answer(request, here=self.agent.lending())

    async def _answer(self, request: web.Request, here: bool) -> web.StreamResponse:
        asked = await self._request(request)
        if isinstance(asked, web.Response):
            return asked
        model, body, data = asked
        conversation = _conversation(model.name, data, request.headers.get(AFFINITY))
        events = self.ledger.events
        started = time.monotonic()
        deadline = started + WAIT
        waited = False
        out: set[str] = set()  # the devices that no longer hold the model, could not load it or could not be reached
        pause = PAUSE
        while True:
            full: list[tuple[str, Peer | None]] = []  # the devices whose slots are all taken, asked again to queue it
            busy = self._resting(model, here)
            for queue, devices in ((False, self._holders(model, here, self.recent.get(conversation))), (True, full)):
                for device, peer in devices:
                    if device in out:
                        continue
                    asked_at, tokens = time.monotonic(), Tokens()
                    try:
                        response = await self._ask(request, model, body, peer, queue, tokens)
                    except Declined as refusal:
                        if refusal.kind == "full" and not queue:
                            full.append((device, peer))
                        elif refusal.kind in (
                            "busy",
                            "full",
                        ):  # full though it may queue: a device that should not say so
                            busy = True
                        else:
                            out.add(device)
                        continue
                    self._remember(conversation, device)
                    self.ledger.answered_by(device, tokens)
                    if queue:
                        events["queued"] += 1
                    elif full:
                        events["elsewhere"] += 1
                    if waited:
                        events["waited"] += 1
                        self.ledger.waited(asked_at - started)
                    return response
            left = deadline - time.monotonic()
            if not busy or left <= 0:
                break
            waited = True
            await asyncio.sleep(min(pause, left))
            pause = min(2 * pause, LONGEST_PAUSE)
        if busy:
            events["refused_busy"] += 1
            self.ledger.waited(time.monotonic() - started)
            return error(503, f"every device that holds {model.name} is busy now", "unavailable", retry=WAIT)
        events["refused"] += 1
        return error(503, f"no free device on the network holds {model.name} now", "unavailable")

    async def lend(self, request: web.Request) -> web.StreamResponse:
        """A request from another device, through the peer door. One that may not queue is refused as "full" when
        every slot of the model's llama-server is taken."""
        agent = self.agent
        asked = await self._request(request)
        if isinstance(asked, web.Response):
            return asked
        model, body, _ = asked
        name, tokens = agent.machine.name, Tokens()
        if not agent.files.complete(model):
            refusal = error(404, f"{name} does not hold {model.name}", "model_not_found")
        elif not agent.lending():
            refusal = error(503, f"{name} is busy with its owner's work", "busy")
        else:
            try:
                response = await self._serve_here(request, model, body, request.headers.get(QUEUE) != "no", tokens)
            except Full:
                refusal = error(503, f"{name} answers as many requests for {model.name} as it can now", "full")
            except Busy:
                refusal = error(503, f"{name} has no free memory for {model.name} now", "busy")
            except Failed as failure:
                log.warning("%s: the device that asked tries the next one", failure)
                refusal = error(503, f"{name} could not load {model.name}", "failed")
            else:
                self.ledger.lent_to(request[DEVICE], tokens)
                return response
        self.ledger.events["declined"] += 1
        return refusal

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

    def _names(self, apart: bool = True) -> dict[str, str]:
        """The name of every device this one knows: itself, those that answer and those away for a while. Devices
        that share a name, as two computers of the same model may, are told apart by the start of their ids."""
        agent = self.agent
        known = [peer.state for peer in agent.peers.values() if peer.state]
        names = {agent.me.device: agent.machine.name} | {
            state["device"]: state["name"] for state in [*known, *agent.away().values()]
        }
        if not apart:
            return names
        shared = {name for name in names.values() if list(names.values()).count(name) > 1}
        return {device: f"{name} [{device[:6]}]" if name in shared else name for device, name in names.items()}

    async def network(self, request: web.Request) -> web.Response:
        agent = self.agent
        known = [peer.state for peer in agent.peers.values() if peer.state]
        away = agent.away()
        names = self._names(apart=False)  # the plan's lines name each device's id beside its name already
        return web.json_response(
            {
                "network": agent.me.network,
                "role": agent.me.role,
                "devices": [agent.state(), *known],
                "unreachable": sorted(
                    device for device, peer in agent.peers.items() if not peer.state and agent.manifest.admits(device)
                ),
                "left_out": agent.left_out(),
                "away": sorted(state["name"] for state in away.values()),
                "plan": [
                    {"device": device, "name": names.get(device, "?"), "models": list(models)}
                    for device, models in sorted(agent.plan.holds.items())
                ],
                "homeless": list(agent.plan.homeless),
                "phones": agent.phones.online(),
                "requests": self.ledger.export(self._names()),
            }
        )

    async def preview(self, request: web.Request) -> web.Response:
        """The plan the devices would make with the catalogue sent, beside the one they make now, and the models each
        holds ready. Nothing changes."""
        try:
            proposed = catalogue.imported(await request.json())
        except ValueError:
            return error(400, "the body is not JSON", "invalid_request_error")
        devices = self.agent.planned()
        return web.json_response(
            {
                "now": asdict(plan(devices, self.agent.catalogue.models)),
                "then": asdict(plan(devices, proposed.models)),
                "names": self._names(),
                "ready": {device.id: sorted(device.ready) for device in devices},
            }
        )

    def app(self) -> web.Application:
        """The gateway."""
        app = web.Application(client_max_size=64 << 20, middlewares=[contained, self.local])
        app.router.add_get("/v1/models", self.models)
        app.router.add_post(f"/v1/{TAIL}", self.gateway)
        app.router.add_get("/network", self.network)
        app.router.add_post("/plan", self.preview)
        return app
