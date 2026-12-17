"""The local device, the models a request may reach and changes the owner confirms."""

import asyncio
import json
from pathlib import Path

from aiohttp import ClientSession, ClientTimeout

from .. import __version__, catalogue, hardware, hub, identity, manifest, peers, phones
from ..cli import network
from ..cli.models import _editable
from ..cli.setup import local_device
from ..cli.setup import setup as setup_command

ASSETS = Path(__file__).parent


def configuration():
    data = json.loads((ASSETS / "settings.json").read_text())
    starter = data["starter"]
    if type(data["refresh_ms"]) is not int or data["refresh_ms"] <= 0:
        raise ValueError("Invalid Studio refresh interval")
    if not all(isinstance(starter[k], str) and starter[k].strip() for k in ("repository", "file")):
        raise ValueError("Invalid Studio starter model")
    return data


def computer(root):
    machine = hardware.detect()
    folder = next(path for path in (root, *root.parents) if path.exists())
    limit = identity.settings(root).max_memory if (root / "settings.toml").exists() else None
    return dict(
        name=machine.name,
        accelerator=machine.accelerator,
        memory=hardware.memory_budget(machine, limit),
        disk=hardware.disk_budget(hardware.disk_free(folder), 0),
        version=__version__,
    )


def available(devices, models, settings, held):
    local = devices[0]["ready"]
    ready = set(local)
    for device in devices[1:]:
        key = device["device"]
        if device["lending"] and held.admits(key) and settings.asks(key, held.unique_name(key)):
            ready.update(device["ready"])
    chat = [
        m
        for m in models
        if m.name in ready and not {"--embedding", "--embeddings", "--reranking", "--rerank"}.intersection(m.flags)
    ]
    return [m.name for m in sorted(chat, key=lambda m: (m.name not in local, m.memory, m.name))]


def snapshot(root):
    if not (root / "identity.json").exists():
        return {"screen": "welcome"}
    me = identity.load(root)
    held = network.settled(me)
    state = network.running(root)
    if state is None:
        return {"screen": "service", "network": me.network, "version": None}
    local = local_device(state, me)
    if local["version"] != __version__:
        return {"screen": "service", "network": me.network, "version": local["version"]}
    devices = [peers.checked(item) for item in state["devices"]]
    models = catalogue.load(root).models
    return dict(
        screen="dashboard",
        network=me.network,
        role=me.role,
        invites=me.invites,
        devices=devices,
        knocking=state["knocking"],
        away=state["away"],
        homeless=state["homeless"],
        paused=(root / "sharing.paused").exists(),
        models={m.name: m.size for m in models},
        chat=available(devices, models, identity.settings(root), held),
    )


async def preview(root, model):
    _editable(root)
    current = catalogue.load(root)
    if current.get(model.name):
        raise ValueError(f"{model.name} already belongs to this network.")
    proposed = current.put(model)
    result = await asyncio.to_thread(network.gateway, root, "/plan", proposed.export())
    if result is None:
        raise ValueError("The gateway did not return a placement plan.")
    hosts = [result["names"][key] for key, names in result["then"]["holds"].items() if model.name in names]
    return proposed, dict(name=model.name, size=model.size, memory=model.memory, hosts=hosts, sha256=model.sha256)


async def stream(session, url, model, messages, emit):
    async with session.post(
        url,
        json=dict(model=model, messages=messages, stream=True),
        allow_redirects=False,
        timeout=ClientTimeout(total=None),
    ) as response:
        if response.status != 200:
            raise ValueError((await response.json())["error"]["message"])
        if response.content_type != "text/event-stream":
            raise ValueError("The gateway did not start a chat stream.")
        emit({"source": response.headers["X-Gramscii-Network-Device"]})
        written = False
        async for line in response.content:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                if not written:
                    raise ValueError("The model sent no message text.")
                return
            event = json.loads(data)
            if "error" in event:
                raise ValueError(event["error"]["message"])
            for choice in event["choices"]:
                if text := choice["delta"].get("content"):
                    emit({"token": text})
                    written = True
        raise ValueError("The stream ended before the answer was complete.")


class Workspace:
    def __init__(self, root, emit):
        self.root, self.emit = root, emit
        self.pending = None
        self.question = None
        self.settings = configuration()

    def display(self, digits):
        self.emit({"digits": digits})

    async def ask(self, event):
        if self.question is not None:
            raise ValueError("A decision is already pending.")
        self.question = asyncio.get_running_loop().create_future()
        try:
            self.emit(event)
            return await self.question
        finally:
            self.question = None

    async def confirm(self, digits, name, kind, knocker):
        return await self.ask({"confirm": dict(digits=digits, name=name, kind=kind, knocker=knocker)}) is True

    async def choose(self, choices):
        index = await self.ask({"choose": choices})
        if type(index) is not int or not 0 <= index < len(choices):
            raise ValueError("Choose one network.")
        return index

    async def operate(self, command):
        root = self.root
        action = command["action"]
        state = await asyncio.to_thread(snapshot, root)
        if action == "refresh":
            self.emit({"state": state})
            return
        if state["screen"] == "welcome" and action in ("create", "join"):
            if action == "create":
                name = command["name"].strip()
                manifest.check_declaration(name, "computer")
                manifest.create(root, name, False, hardware.machine_name())
            else:
                await network.join(None, dialog=self)
            self.emit({"installing": True})
            await setup_command(None)
            return
        if state["screen"] == "service" and action == "install":
            await setup_command(None)
            return
        if state["screen"] != "dashboard":
            raise ValueError("Connect this computer first.")
        if action == "share":
            paused = root / "sharing.paused"
            if command["pause"] is True:
                paused.touch(exist_ok=True)
            elif command["pause"] is False:
                paused.unlink(missing_ok=True)
            else:
                raise ValueError("Choose whether to pause sharing.")
        elif action == "phone":
            if not state["invites"]:
                raise ValueError("Only a computer that can invite devices can pair a phone.")
            links = phones.setup_links(root, identity.settings(root))
            if not links:
                self.emit({"noPhoneAddress": True})
                return
            for link in links:
                link["codes"] = {key: phones.qr_rows(link[key]) for key in ("setup", "app")}
            if await self.ask({"phoneSetup": links, "fingerprint": phones.fingerprint(root)}) is not True:
                raise ValueError("Phone invitation not confirmed.")
            await network.invite(dialog=self, phone_only=True)
        elif action in ("invite", "admit"):
            guest = command["guest"]
            if type(guest) is not bool:
                raise ValueError("Choose an access level.")
            if action == "admit":
                await network.admit(command["name"], guest, dialog=self)
            else:
                await network.invite(guest, dialog=self)
        elif action == "preview":
            _editable(root)
            self.pending = None
            starter = self.settings["starter"]
            async with ClientSession() as session:
                model = await hub.resolve(session, starter["repository"], starter["file"], None, None, ())
            _, plan = await preview(root, model)
            self.pending = model, plan
            self.emit({"plan": plan})
        elif action == "add":
            if self.pending is None:
                raise ValueError("Check the model first.")
            model, plan = self.pending
            self.pending = None
            proposed, fresh = await preview(root, model)
            if plan != fresh or not fresh["hosts"] or command["sha256"] != model.sha256:
                raise ValueError("Check the placement again before adding the model.")
            catalogue.save(root, proposed)
        elif action == "chat":
            if command["model"] not in state["chat"]:
                raise ValueError("This model is no longer ready.")
            messages = command["messages"]
            if (
                not isinstance(messages, list)
                or not messages
                or any(
                    set(m) != {"role", "content"}
                    or m["role"] not in ("user", "assistant")
                    or not isinstance(m["content"], str)
                    for m in messages
                )
            ):
                raise ValueError("Expected a conversation.")
            url = f"http://127.0.0.1:{network.gateway_port(root)}/v1/chat/completions"
            async with ClientSession() as session:
                await stream(session, url, command["model"], messages, self.emit)
        else:
            raise ValueError("Unknown desktop operation.")
