"""The other devices of the network as this device reaches them: one request over TLS, the state each gives of itself,
checked before the plan or the gateway reads it, which devices answer now, and the new network key handed to the
devices that stay when one is revoked in a network without a server."""

import asyncio
import json
import time
from dataclasses import dataclass, field

from aiohttp import ClientError, ClientSession, ClientTimeout

from . import identity, manifest, speed
from .discovery import Seen
from .placement import RANK
from .reports import Once

# The shape of what devices tell each other. A device of another protocol is neither believed nor counted on: the
# older one is to be updated.
PROTOCOL = 7
FIELDS = {
    "device": str,
    "name": str,
    "kind": str,
    "version": str,
    "llama": str,
    "options": list,
    "network": str,
    "catalogue": str,
    "manifest": str,
    "accelerator": str,
    "memory": int,
    "disk": int,
    "lends": bool,
    "ready": list,
    "downloads": bool,
    "lending": bool,
    "active": int,
    "fetching": dict,  # the model downloading now -> the bytes of it already there
    "stalled": list,  # the models whose download failed there and waits to be tried again
    "speed": int,  # the memory it reads a second, in MB, measured from its answers; 0 until it answered (speed.py)
    "rates": dict,  # each model it answered with -> the tokens a second it writes it at
}
_unbelieved = Once("states not believed")
_refusals = Once("refusals by other devices")


def checked(state) -> dict:
    """A state another device gave of itself, whole and of this protocol; raises ValueError naming what is wrong."""
    if not isinstance(state, dict):
        raise ValueError("a state is an object")
    if state.get("protocol") != PROTOCOL:
        raise ValueError(
            f"it speaks protocol {state.get('protocol')} (gramscii-network {state.get('version')}) and this device"
            f" {PROTOCOL}: update the older one"
        )
    for key, kind in FIELDS.items():
        value = state.get(key)
        if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
            raise ValueError(f"its {key} is {value!r}")
    if state["accelerator"] not in RANK or min(state["memory"], state["disk"], state["active"]) < 0:
        raise ValueError(f"its accelerator, memory, disk or work is not one this device knows: {state!r}")
    if not all(isinstance(name, str) for name in state["ready"]):
        raise ValueError("its ready models are not names")
    if not all(isinstance(option, str) for option in state["options"]):
        raise ValueError("its llama-server options are not names")
    if not all(isinstance(name, str) for name in state["stalled"]) or not all(
        isinstance(name, str) and type(done) is int and done >= 0 for name, done in state["fetching"].items()
    ):
        raise ValueError("its downloads are not names with the bytes already there")
    if not speed.checked(state["speed"], state["rates"]):
        raise ValueError("its speed is not a number of MB a second with positive paces for its models")
    return state


def believed(device: str, state) -> dict | None:
    """The state `device` gave, when it is checked; None otherwise, the reason logged once."""
    try:
        return checked(state)
    except ValueError as wrong:
        _unbelieved.warn(f"device {device} is not believed: {wrong}", device)
        return None


@dataclass
class Peer:
    """Another device as this one knows it: where it was seen and the state it last gave."""

    seen: Seen
    state: dict | None = None
    misses: int = 0
    heard: float = field(default_factory=time.monotonic)


async def call(session: ClientSession, client_ssl, seen: Seen, method: str, path: str, **options):
    """One request to a device of the network, trying its addresses in turn; None when none answers."""
    for address in seen.addresses:
        try:
            async with session.request(
                method,
                f"https://{address}:{seen.port}{path}",
                ssl=client_ssl,
                server_hostname=identity.hostname(seen.device),
                timeout=ClientTimeout(total=4),
                **options,
            ) as response:
                if response.status == 200:
                    return await response.json()
                try:
                    said = (await response.json())["error"]["message"]
                except (ClientError, ValueError, KeyError, TypeError):
                    said = response.reason
                _refusals.warn(f"device {seen.device} refused {method} {path}: {said}", seen.device)
                return None
        except (ClientError, TimeoutError, OSError, ValueError):  # ValueError: an answer that is not JSON
            continue
    return None


async def answering(me: identity.Identity, session: ClientSession, seen: dict[str, Seen]) -> list[str]:
    """The devices at `seen`, among those the manifest admits, that answer now."""
    client = me.context(server=False)
    devices = [entry.device for entry in manifest.load(me.root).admitted if entry.device in seen]
    answers = await asyncio.gather(*(call(session, client, seen[device], "GET", "/state") for device in devices))
    return [device for device, answer in zip(devices, answers, strict=True) if answer is not None]


PENDING = "rekey.json"  # the new network key still to hand over, while a revocation without a server runs (mode 600)


def interrupted(me: identity.Identity) -> bool:
    """Whether a revocation without a server stopped on this device before it ended."""
    return (me.root / PENDING).exists()


async def rekey(
    me: identity.Identity, session: ClientSession, gone: set[str], answered: list[str], seen: dict[str, Seen]
) -> tuple[list[str], list[str]]:
    """Revokes the devices in `gone` in a network without a server, where each of them still holds the network's key:
    a new key for the computers that stay, handed over TLS to those that `answered`, and installed here. Every other
    computer is revoked too. Phones hold no network key: they stay, with certificates under the new key. What is to be
    handed over is kept on the disk first, so a revocation that stops halfway can be finished (`hand_over`): the
    devices that took the new key are not left apart. Returns the devices that took it and those that did not."""
    computers = {entry.device for entry in manifest.load(me.root).admitted if entry.kind == "computer"}
    stay = computers - gone - {me.device}
    packages = manifest.rekeyed(me, gone | (stay - set(answered)))
    pending = {device: packages[device] for device in [*answered, me.device] if device in packages}
    identity.store(me.root / PENDING, json.dumps(pending).encode(), secret=True)
    return await hand_over(me, session, seen)


async def hand_over(
    me: identity.Identity, session: ClientSession, seen: dict[str, Seen]
) -> tuple[list[str], list[str]]:
    """Hands the new network key kept on the disk to each device still to take it that answers at `seen`, then
    installs it here and forgets it. Returns the devices that took it and those that did not."""
    path = me.root / PENDING
    pending: dict[str, dict] = json.loads(path.read_text())
    client = me.context(server=False)
    took, missed = [], []
    for device in [device for device in pending if device != me.device]:
        if device in seen and await call(session, client, seen[device], "POST", "/rekey", json=pending[device]):
            took.append(device)
            del pending[device]
            identity.store(path, json.dumps(pending).encode(), secret=True)
        else:
            missed.append(device)
    manifest.install(me, pending[me.device])
    path.unlink()
    return took, missed
