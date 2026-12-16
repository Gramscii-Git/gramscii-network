"""The setup command, which the installer runs and which may run again at any time: llama-server found or installed,
this computer in a network, by asking to join the one on the wifi or by making one, and the agent running as a
service of this user from then on."""

import asyncio
import json
import re
import shutil
import time
from argparse import Namespace
from pathlib import Path

from .. import catalogue, hardware, identity, llama, manifest
from ..discovery import SERVICE, browse
from .network import join, running
from .service import service

STARTING = 30  # seconds the agent is given to answer once the service started it


def point(root: Path, program: str) -> None:
    """Names llama-server in settings.toml by its path when the PATH does not lead to it, as for the build this
    program installed: the service then runs it wherever it is."""
    path = root / "settings.toml"
    text = path.read_text()
    named = identity.settings(root).llama_server
    if shutil.which(named) is not None or named == program:
        return
    line = re.compile(r"^llama_server\s*=.*$", re.MULTILINE)
    entry = f"llama_server = {json.dumps(program)}"
    text = line.sub(entry, text, count=1) if line.search(text) else f"{text.rstrip()}\n{entry}\n"
    identity.store(path, text.encode(), secret=False)


async def _networks() -> int:
    """How many networks announce devices on this wifi now: only their ids travel, which say nothing else."""
    return len({info.properties.get(b"network") for _, info in await browse(SERVICE, 5)})


async def _enter(root: Path) -> bool:
    """Brings this computer into a network; whether it made a new one."""
    print("Looking for a network on this wifi...")
    if await _networks():
        await join(None)
        return False
    answer = await asyncio.to_thread(
        input,
        "No network answers on this wifi. Make a new one on this computer? (no: wait for a computer of a network to"
        " let this one in, as when the network is not started yet) [y/N] ",
    )
    if answer.strip().lower() not in ("y", "yes"):
        await join(None)
        return False
    name = (await asyncio.to_thread(input, "Its name [home]: ")).strip() or "home"
    me = manifest.create(root, name, False, hardware.machine_name())
    print(f"Network {me.network!r} made on this computer: other computers join it by running the installer.")
    return True


async def _started(root: Path) -> dict | None:
    deadline = time.monotonic() + STARTING
    while time.monotonic() < deadline:
        network = await asyncio.to_thread(running, root)
        if network is not None:
            return network
        await asyncio.sleep(1)
    return None


async def setup(args) -> None:
    root = identity.home()
    inside = (root / "identity.json").exists()
    named = identity.settings(root).llama_server if (root / "settings.toml").exists() else "llama-server"
    program = await asyncio.to_thread(llama.ensure, named)
    print(f"llama-server: {program}")
    made = False if inside else await _enter(root)
    point(root, program)
    service(Namespace(action="install"))
    network = await _started(root)
    if network is None:
        raise SystemExit(f"The service did not answer within {STARTING} seconds: its log is {root / 'logs'}.")
    others = len(network["devices"]) - 1
    print(f"This computer runs in {network['network']!r}, with {others} other device{'s' * (others != 1)} seen now.")
    if made and not catalogue.load(root).models:
        print(
            "The network has no models yet: find one with `gramscii-network search <words>` and add it with"
            " `gramscii-network add <repository>`; every device then keeps its share."
        )
    print("`gramscii-network status` shows the network; `gramscii-network connect` the settings for apps.")
