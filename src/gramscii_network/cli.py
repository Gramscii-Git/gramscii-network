"""gramscii-network: devices on one private network share their local AI models."""

import argparse
import asyncio
import json
import logging
import socket
import sys
import urllib.error
import urllib.request

from aiohttp import ClientSession, web
from zeroconf import IPVersion

from . import __version__, agent, catalogue, hardware, hub, identity, pairing
from .backend import Downloading, Files
from .discovery import Announcer, addresses, browse
from .placement import Device, plan

GB = 1e9


def _gb(value: int) -> str:
    return f"{value / GB:.1f} GB"


def _running(root) -> dict | None:
    """The running agent's view of the network, or None when the agent is not running on this device."""
    port = identity.settings(root).gateway_port if (root / "settings.toml").exists() else 8471
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/network", timeout=5) as response:
            return json.load(response)
    except (urllib.error.URLError, TimeoutError):
        return None


def _here(root) -> tuple[hardware.Hardware, Device, Files]:
    files = Files(root / "models")
    machine = hardware.detect(files.root)
    max_memory = identity.settings(root).max_memory if (root / "settings.toml").exists() else None
    held = files.held(catalogue.load(root).models)
    own = Device(
        "this", machine.accelerator, hardware.memory_budget(machine, max_memory), hardware.disk_budget(machine, held)
    )
    return machine, own, files


def _editable(root) -> None:
    if (root / "identity.json").exists() and identity.load(root).role == "member":
        raise SystemExit("This network has a server: change its catalogue on the server.")


# The network.


def create(args) -> None:
    me = identity.create(identity.home(), args.name, server=args.server)
    kind = "with this device as its server" if args.server else "without a server"
    print(f"Network {me.network!r} created on this device, {kind} ({me.root}).")
    print(
        "Choose its models with `gramscii-network search` and `gramscii-network add`, start it with"
        " `gramscii-network start`, and add a device with `gramscii-network invite` here and"
        " `gramscii-network join` there."
    )


async def _invite() -> None:
    root = identity.home()
    me = identity.load(root)
    if not me.invites:
        raise SystemExit("In a network with a server, new devices are invited from the server.")
    settings = identity.settings(root)
    name = hardware.detect(root / "models").name
    server = (
        {"device": me.device, "addresses": addresses(), "port": settings.peer_port} if me.role == "server" else None
    )

    async def confirm(digits: str) -> bool:
        print(f"\nThe new device shows a code. This device's code is: {digits}")
        answer = await asyncio.to_thread(input, "Are the two codes the same? [y/N] ")
        return answer.strip().lower() in ("y", "yes")

    invitation = pairing.Invitation(lambda public: me.bundle(public, server), confirm)
    runner = web.AppRunner(invitation.app(), access_log=None)
    await runner.setup()
    listener = socket.socket()
    listener.bind(("0.0.0.0", 0))
    port = listener.getsockname()[1]
    await web.SockSite(runner, listener).start()
    announcer = Announcer(
        pairing.SERVICE, me.device, port, {"name": name, "network_name": me.network}, None, lambda device, seen: None
    )
    await announcer.start()
    print(
        f"Invitation to {me.network!r} open for {pairing.WINDOW // 60} minutes: run `gramscii-network join` on the"
        f" new device. Where devices cannot find each other, run `gramscii-network join --address"
        f" {(addresses() or ['<this address>'])[0]}:{port}`."
    )
    try:
        paired = await asyncio.wait_for(invitation.done, pairing.WINDOW)
        print("Device paired." if paired else "Pairing refused: no device was added.")
    except TimeoutError:
        print("The invitation expired: no device was added.")
    finally:
        await announcer.stop()
        await runner.cleanup()


async def _join(address: str | None) -> None:
    root = identity.home()
    if (root / "identity.json").exists():
        raise SystemExit(f"This device already belongs to a network ({root}).")
    if address:
        host, _, port = address.rpartition(":")
    else:
        print("Looking for an invitation on this network...")
        found = await browse(pairing.SERVICE, 5)
        if not found:
            raise SystemExit(
                "No invitation found: run `gramscii-network invite` on a device of the network, or pass"
                " the address it prints with --address."
            )
        for number, (_, info) in enumerate(found, 1):
            properties = {key.decode(): (value or b"").decode() for key, value in info.properties.items()}
            print(f"  {number}. {properties.get('network_name', '?')} on {properties.get('name', '?')}")
        choice = int(await asyncio.to_thread(input, "Which one? ")) - 1 if len(found) > 1 else 0
        info = found[choice][1]
        host, port = info.parsed_addresses(IPVersion.V4Only)[0], info.port
    key, public = identity.device_key()
    bundle = await pairing.join(
        host,
        int(port),
        public,
        lambda digits: print(f"\nCode: {digits}\nCheck that the other device shows the same code and confirm there."),
    )
    me = identity.join(root, bundle, key)
    kind = "with a server" if me.role == "member" else "without a server"
    print(f"This device is now in {me.network!r}, {kind}. Start it with `gramscii-network start`.")


def start(args) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    asyncio.run(agent.run(identity.home()))


def status(args) -> None:
    root = identity.home()
    network = _running(root)
    if network is None:
        machine, own, _ = _here(root)
        alone = plan([own], catalogue.load(root).models)
        print("gramscii-network is not running on this device.")
        print(
            f"{machine.name}: {machine.accelerator}, {_gb(machine.memory)} of memory, {_gb(own.memory)} for"
            f" models, {_gb(own.disk)} of disk for their files."
        )
        if not alone.holds["this"] and not alone.homeless:
            print("The catalogue is empty: choose models with `gramscii-network search` and `gramscii-network add`.")
            return
        print("On its own it would keep: " + (", ".join(alone.holds["this"]) or "nothing"))
        if alone.homeless:
            print("It has no room for: " + ", ".join(alone.homeless))
        return
    kind = {"mesh": "without a server", "server": "this device is its server", "member": "with a server"}
    print(f"Network {network['network']!r}, {kind[network['role']]}")
    for device in network["devices"]:
        lending = "lends" if device["lending"] else "does not lend now"
        print(
            f"  {device['name']} [{device['device']}], version {device['version']}: {device['accelerator']},"
            f" {_gb(device['memory'])} for models, {lending}, ready: {', '.join(device['ready']) or 'nothing yet'}"
        )
    if network["unreachable"]:
        print("  unreachable: " + ", ".join(network["unreachable"]))
    print("Plan")
    for entry in network["plan"]:
        print(f"  {entry['name']} [{entry['device']}]: {', '.join(entry['models']) or 'nothing'}")
    if network["homeless"]:
        print("No device has room for: " + ", ".join(network["homeless"]))


# The models.


async def _search(words: str, limit: int) -> None:
    async with ClientSession() as session:
        found = await hub.search(session, words, limit)
    if not found:
        print("No open GGUF repository matches.")
    for repo, downloads in found:
        print(f"  {repo}  ({downloads:,} downloads)")
    print("Add one with `gramscii-network add <repository>`.")


async def _add(args) -> None:
    root = identity.home()
    _editable(root)
    async with ClientSession() as session:
        model = await hub.resolve(session, args.repository, args.file, args.name, args.context, tuple(args.arg))
    current = catalogue.load(root)
    if current.get(model.name):
        raise SystemExit(f"The catalogue already has {model.name!r}: remove it first or choose another --name.")
    catalogue.save(root, current.put(model))
    print(
        f"Added {model.name}: {model.file}, {_gb(model.bytes)}, about {_gb(model.memory)} of memory when loaded,"
        f" pinned to {model.url.split('/resolve/')[1].split('/')[0][:12]} and sha256 {model.sha256[:12]}."
    )


def remove(args) -> None:
    root = identity.home()
    _editable(root)
    catalogue.save(root, catalogue.load(root).remove(args.name))
    print(f"Removed {args.name} from the catalogue; its file stays on the devices that hold it.")


def models(args) -> None:
    root = identity.home()
    entries = catalogue.load(root).models
    if not entries:
        print("The catalogue is empty: choose models with `gramscii-network search` and `gramscii-network add`.")
        return
    _, own, files = _here(root)
    network = _running(root)
    holders: dict[str, list[str]] = {}
    for device in network["devices"] if network else []:
        for name in device["ready"]:
            holders.setdefault(name, []).append(device["name"])
    for model in entries:
        fits = (
            "fits here"
            if model.memory <= own.memory and model.bytes <= own.disk + files.held((model,))
            else "too large for this device"
        )
        where = f", held by {', '.join(holders[model.name])}" if model.name in holders else ""
        here = ", downloaded here" if files.ready(model) else ""
        print(f"  {model.name}: {_gb(model.bytes)} file, {_gb(model.memory)} loaded, {fits}{here}{where}")


async def _download(names: list[str]) -> None:
    root = identity.home()
    entries = catalogue.load(root)
    if names:
        chosen = [entries.get(name) for name in names]
        if None in chosen:
            unknown = [name for name, model in zip(names, chosen, strict=True) if model is None]
            raise SystemExit(f"The catalogue has no model {', '.join(unknown)}.")
    else:
        network = _running(root)
        me = identity.load(root) if (root / "identity.json").exists() else None
        if network and me:
            share = next((entry["models"] for entry in network["plan"] if entry["device"] == me.device), [])
        else:
            share = plan([_here(root)[1]], entries.models).holds["this"]
        chosen = [entries.get(name) for name in share]
    files = Files(root / "models")
    me = identity.load(root) if (root / "identity.json").exists() else None
    async with ClientSession() as session:
        for model in chosen:
            if files.ready(model):
                print(f"{model.name}: already here")
                continue

            def progress(done: int, total: int, name=model.name) -> None:
                sys.stdout.write(f"\r{name}: {100 * done // total}% of {_gb(total)}")
                sys.stdout.flush()

            if me:
                url, options = agent.source(me, model, me.context(server=False))
            else:
                url, options = model.url, {}
            try:
                await files.fetch(model, session, url, progress, **options)
                print(f"\r{model.name}: ready, sha256 checked")
            except Downloading:
                print(f"{model.name}: another process on this device is downloading it")
    if not chosen:
        print("Nothing to download: the catalogue is empty or gives this device no model.")


def main() -> None:
    parser = argparse.ArgumentParser(prog="gramscii-network", description=__doc__)
    parser.add_argument("--version", action="version", version=f"gramscii-network {__version__}")
    commands = parser.add_subparsers(required=True)
    command = commands.add_parser("create", help="make a new network on this device")
    command.add_argument("name", nargs="?", default="home")
    command.add_argument("--server", action="store_true", help="this device is the network's server")
    command.set_defaults(run=create)
    commands.add_parser("invite", help="let one new device join").set_defaults(run=lambda a: asyncio.run(_invite()))
    command = commands.add_parser("join", help="join a network that invited this device")
    command.add_argument("--address", help="the invitation's address, where devices cannot find each other")
    command.set_defaults(run=lambda a: asyncio.run(_join(a.address)))
    commands.add_parser("start", help="run this device in the network").set_defaults(run=start)
    commands.add_parser("status", help="what the network holds, or what fits here").set_defaults(run=status)
    command = commands.add_parser("search", help="find open GGUF models on Hugging Face")
    command.add_argument("words")
    command.add_argument("--limit", type=int, default=10)
    command.set_defaults(run=lambda a: asyncio.run(_search(a.words, a.limit)))
    command = commands.add_parser("add", help="add a Hugging Face model to the network's catalogue")
    command.add_argument("repository", help="for example ggml-org/gemma-4-E2B-it-GGUF")
    command.add_argument("--file", help="the GGUF file, when the repository has several")
    command.add_argument("--name", help="the name apps ask for; the file's name by default")
    command.add_argument("--context", type=int, default=8192, help="tokens of context (default 8192)")
    command.add_argument(
        "--arg",
        action="append",
        default=[],
        help="a llama-server argument, repeated for each (for example --arg=--embedding)",
    )
    command.set_defaults(run=lambda a: asyncio.run(_add(a)))
    command = commands.add_parser("remove", help="remove a model from the network's catalogue")
    command.add_argument("name")
    command.set_defaults(run=remove)
    commands.add_parser("models", help="the catalogue, and what fits on this device").set_defaults(run=models)
    command = commands.add_parser("download", help="download models now (by default, this device's share)")
    command.add_argument("names", nargs="*")
    command.set_defaults(run=lambda a: asyncio.run(_download(a.names)))
    args = parser.parse_args()
    args.run(args)
