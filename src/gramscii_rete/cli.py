"""gramscii-rete create | invite | join | start | status"""

import argparse
import asyncio
import json
import logging
import socket
import urllib.error
import urllib.request

from aiohttp import web
from zeroconf import IPVersion

from . import agent, hardware, identity, pairing
from .backend import Files
from .catalogue import load
from .discovery import Announcer, browse
from .placement import Device, plan

GB = 1e9


def _gb(value: int) -> str:
    return f"{value / GB:.1f} GB"


def create(args) -> None:
    me = identity.create(identity.home(), args.name)
    print(f"Network {me.network!r} created on this device ({me.root}).")
    print(
        "Start it with `gramscii-rete start`; add a device with `gramscii-rete invite` here and"
        " `gramscii-rete join` there."
    )


async def _invite() -> None:
    root = identity.home()
    me = identity.load(root)
    name = hardware.detect(root / "models").name

    async def confirm(digits: str) -> bool:
        print(f"\nThe new device shows a code. This device's code is: {digits}")
        answer = await asyncio.to_thread(input, "Are the two codes the same? [y/N] ")
        return answer.strip().lower() in ("y", "yes", "s", "si", "sì")

    invitation = pairing.Invitation(me.bundle(), confirm)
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
        f"Invitation to {me.network!r} open for {pairing.WINDOW // 60} minutes:"
        " run `gramscii-rete join` on the new device, on the same wifi."
    )
    try:
        paired = await asyncio.wait_for(invitation.done, pairing.WINDOW)
        print("Device paired." if paired else "Pairing refused: no device was added.")
    except TimeoutError:
        print("The invitation expired: no device was added.")
    finally:
        await announcer.stop()
        await runner.cleanup()


async def _join() -> None:
    root = identity.home()
    if (root / "identity.json").exists():
        raise SystemExit(f"This device already belongs to a network ({root}).")
    print("Looking for an invitation on this wifi...")
    found = await browse(pairing.SERVICE, 5)
    if not found:
        raise SystemExit(
            "No invitation found: run `gramscii-rete invite` on a device of the network, on the same wifi."
        )
    for number, (_, info) in enumerate(found, 1):
        properties = {key.decode(): (value or b"").decode() for key, value in info.properties.items()}
        print(f"  {number}. {properties.get('network_name', '?')} on {properties.get('name', '?')}")
    choice = 0
    if len(found) > 1:
        choice = int(await asyncio.to_thread(input, "Which one? ")) - 1
    info = found[choice][1]
    bundle = await pairing.join(
        info.parsed_addresses(IPVersion.V4Only)[0],
        info.port,
        lambda digits: print(f"\nCode: {digits}\nCheck that the other device shows the same code and confirm there."),
    )
    me = identity.join(root, bundle)
    print(f"This device is now in {me.network!r}. Start it with `gramscii-rete start`.")


def start(args) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    asyncio.run(agent.run(identity.home()))


def _alone(root) -> None:
    catalogue = load()
    files = Files(root / "models")
    machine = hardware.detect(files.root)
    max_memory = identity.settings(root).max_memory if (root / "settings.toml").exists() else None
    own = Device(
        "this",
        machine.accelerator,
        hardware.memory_budget(machine, max_memory),
        hardware.disk_budget(machine, files.held(catalogue.models)),
    )
    alone = plan([own], catalogue.models)
    print(
        f"{machine.name}: {machine.accelerator}, {_gb(machine.memory)} of memory,"
        f" {_gb(own.memory)} for models, {_gb(own.disk)} of disk for their files."
    )
    print("On its own it would keep: " + (", ".join(alone.holds["this"]) or "nothing"))
    if alone.homeless:
        print("It has no room for: " + ", ".join(alone.homeless))


def status(args) -> None:
    root = identity.home()
    port = identity.settings(root).gateway_port if (root / "settings.toml").exists() else 8471
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/network", timeout=5) as response:
            network = json.load(response)
    except (urllib.error.URLError, TimeoutError):
        print("gramscii-rete is not running on this device.")
        _alone(root)
        return
    print(f"Network {network['network']!r}")
    for device in network["devices"]:
        lending = "lends" if device["lending"] else "busy"
        print(
            f"  {device['name']} [{device['device']}]: {device['accelerator']},"
            f" {_gb(device['memory'])} for models, {lending}, ready: {', '.join(device['ready']) or 'nothing yet'}"
        )
    if network["unreachable"]:
        print("  unreachable: " + ", ".join(network["unreachable"]))
    print("Plan")
    for entry in network["plan"]:
        print(f"  {entry['name']} [{entry['device']}]: {', '.join(entry['models']) or 'nothing'}")
    if network["homeless"]:
        print("No device has room for: " + ", ".join(network["homeless"]))


def main() -> None:
    parser = argparse.ArgumentParser(prog="gramscii-rete", description=__doc__)
    commands = parser.add_subparsers(required=True)
    command = commands.add_parser("create", help="make a new network on this device")
    command.add_argument("name", nargs="?", default="home")
    command.set_defaults(run=create)
    commands.add_parser("invite", help="let one new device join").set_defaults(run=lambda args: asyncio.run(_invite()))
    commands.add_parser("join", help="join a network that invited this device").set_defaults(
        run=lambda args: asyncio.run(_join())
    )
    commands.add_parser("start", help="run this device in the network").set_defaults(run=start)
    commands.add_parser("status", help="what the network holds, or what fits here").set_defaults(run=status)
    args = parser.parse_args()
    args.run(args)
