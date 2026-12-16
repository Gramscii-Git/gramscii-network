"""gramscii-network: devices on one private network share their local AI models."""

import argparse
import asyncio

from .. import __version__
from .agents import connect
from .models import add, download, list_models, remove, search
from .network import admit, create, devices, invite, join, phone, revoke, server, start, status
from .service import service
from .setup import setup


def main() -> None:
    parser = argparse.ArgumentParser(prog="gramscii-network", description=__doc__)
    parser.add_argument("--version", action="version", version=f"gramscii-network {__version__}")
    commands = parser.add_subparsers(required=True)
    from ..studio import launch

    command = commands.add_parser("studio", help="open the private desktop interface on this computer")
    command.add_argument("--native", action="store_true", help=argparse.SUPPRESS)
    command.set_defaults(run=lambda a: asyncio.run(launch(a.native)))
    command = commands.add_parser(
        "setup", help="install llama-server if missing, join the network on the wifi or make one, run as a service"
    )
    command.set_defaults(run=lambda a: asyncio.run(setup(a)))
    command = commands.add_parser("admit", help="let in a computer that asks to join, as setup makes it ask")
    command.add_argument("name", nargs="?", help="its name, when several ask")
    command.add_argument("--guest", action="store_true", help="without a server: it joins without the network's key")
    command.set_defaults(run=lambda a: asyncio.run(admit(a.name, a.guest)))
    command = commands.add_parser("create", help="make a new network on this device")
    command.add_argument("name", nargs="?", default="home")
    command.add_argument("--server", action="store_true", help="this device is the network's server")
    command.set_defaults(run=create)
    command = commands.add_parser("invite", help="let one new device join")
    command.add_argument(
        "--guest",
        action="store_true",
        help="without a server: the computer joins without the network's key, so it can neither admit nor revoke",
    )
    command.set_defaults(run=lambda a: asyncio.run(invite(a.guest)))
    command = commands.add_parser(
        "join", help="join a network: through an open invitation, or by asking until a device admits this one"
    )
    command.add_argument("--address", help="the invitation's address, where devices cannot find each other")
    command.set_defaults(run=lambda a: asyncio.run(join(a.address)))
    command = commands.add_parser("start", help="run this device in the network")
    command.add_argument("--log", action="store_true", help="write the log to logs/agent.log, kept to a few files")
    command.set_defaults(run=start)
    command = commands.add_parser("service", help="run this device in the network at every login, as a service")
    command.add_argument("action", choices=("install", "remove"))
    command.set_defaults(run=service)
    command = commands.add_parser("server", help="on a member: where the network's server is now")
    command.add_argument("addresses", nargs="+", help="its addresses or host names, the first tried first")
    command.add_argument("--port", type=int, help="its peer_port, when it changed")
    command.set_defaults(run=server)
    commands.add_parser("phone", help="how to add a phone to the network").set_defaults(run=phone)
    commands.add_parser("devices", help="the devices the manifest admits, and those revoked").set_defaults(run=devices)
    command = commands.add_parser("revoke", help="take a device out of the network")
    command.add_argument("device", nargs="?", help="its id, or its name when no other device has it")
    command.add_argument("--yes", action="store_true", help="do not ask before going ahead")
    command.add_argument("--finish", action="store_true", help="end a revocation that was interrupted")
    command.set_defaults(run=lambda a: asyncio.run(revoke(a.device, a.yes, a.finish)))
    commands.add_parser("status", help="what the network holds, or what fits here").set_defaults(run=status)
    command = commands.add_parser("connect", help="the settings that point apps and agents at this device's gateway")
    command.add_argument("--model", help="the model the settings name; the first the gateway serves by default")
    command.set_defaults(run=connect)
    command = commands.add_parser("search", help="find open GGUF models on Hugging Face")
    command.add_argument("words")
    command.add_argument("--limit", type=int, default=10)
    command.set_defaults(run=lambda a: asyncio.run(search(a.words, a.limit)))
    command = commands.add_parser("add", help="add a Hugging Face model to the network's catalogue")
    command.add_argument("repository", help="for example ggml-org/gemma-4-E2B-it-GGUF")
    command.add_argument("--file", help="the GGUF file, when the repository has several")
    command.add_argument("--name", help="the name apps ask for; the file's name by default")
    command.add_argument(
        "--context",
        type=int,
        help="tokens of context of each request (default 8192, or what the model was trained for when less)",
    )
    command.add_argument(
        "--slots", type=int, help="requests it answers at once, each with the whole context (default 1)"
    )
    command.add_argument(
        "--arg",
        action="append",
        default=[],
        help="a llama-server argument, repeated for each (for example --arg=--embedding or --arg=-fa=on)",
    )
    command.add_argument("--draft", help="a repository whose GGUF file llama-server drafts with, of the same family")
    command.add_argument("--draft-file", help="the draft model's GGUF file, when its repository has several")
    command.add_argument("--plan", action="store_true", help="show what the plan would become, changing nothing")
    command.set_defaults(run=lambda a: asyncio.run(add(a)))
    command = commands.add_parser("remove", help="remove a model from the network's catalogue")
    command.add_argument("name")
    command.add_argument("--plan", action="store_true", help="show what the plan would become, changing nothing")
    command.set_defaults(run=remove)
    commands.add_parser("models", help="the catalogue, and what fits on this device").set_defaults(run=list_models)
    command = commands.add_parser("download", help="download models now (by default, this device's share)")
    command.add_argument("names", nargs="*")
    command.set_defaults(run=lambda a: asyncio.run(download(a.names)))
    args = parser.parse_args()
    args.run(args)
