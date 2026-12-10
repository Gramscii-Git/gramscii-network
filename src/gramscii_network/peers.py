"""The other devices of the network as this device reaches them: one request over TLS, the state each gives of itself,
checked before the plan or the gateway reads it, which devices answer now, and the new network key handed to the
devices that stay when one is revoked in a network without a server."""

import asyncio
import logging
import time
from dataclasses import dataclass, field

from aiohttp import ClientError, ClientSession, ClientTimeout

from . import identity, manifest
from .discovery import Seen
from .placement import RANK

log = logging.getLogger("gramscii-network")

# The shape of what devices tell each other. A device of another protocol is neither believed nor counted on: the
# older one is to be updated.
PROTOCOL = 1
FIELDS = {
    "device": str,
    "name": str,
    "kind": str,
    "version": str,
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
}
_reported: set[str] = set()  # refusals already logged, so a device that keeps refusing is reported once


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
    return state


def believed(device: str, state) -> dict | None:
    """The state `device` gave, when it is checked; None otherwise, the reason logged once."""
    try:
        return checked(state)
    except ValueError as wrong:
        report = f"device {device} is not believed: {wrong}"
        if report not in _reported:
            _reported.add(report)
            log.warning(report)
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
                report = f"device {seen.device} refused {method} {path}: {said}"
                if report not in _reported:
                    _reported.add(report)
                    log.warning(report)
                return None
        except (ClientError, TimeoutError, OSError):
            continue
    return None


async def answering(me: identity.Identity, session: ClientSession, seen: dict[str, Seen]) -> list[str]:
    """The devices at `seen`, among those the manifest admits, that answer now."""
    client = me.context(server=False)
    devices = [entry.device for entry in manifest.load(me.root).admitted if entry.device in seen]
    answers = await asyncio.gather(*(call(session, client, seen[device], "GET", "/state") for device in devices))
    return [device for device, answer in zip(devices, answers, strict=True) if answer is not None]


async def rekey(
    me: identity.Identity, session: ClientSession, gone: set[str], answered: list[str], seen: dict[str, Seen]
) -> list[str]:
    """Revokes the devices in `gone` in a network without a server, where each of them still holds the network's key:
    a new key for the computers that stay, handed over TLS to those that `answered`, and installed here. Every other
    computer is revoked too. Phones hold no network key: they stay, with certificates under the new key. Returns the
    devices that took the new key."""
    computers = {entry.device for entry in manifest.load(me.root).admitted if entry.kind == "computer"}
    stay = computers - gone - {me.device}
    packages = manifest.rekeyed(me, gone | (stay - set(answered)))
    client = me.context(server=False)
    took = [
        device
        for device in answered
        if device in packages and await call(session, client, seen[device], "POST", "/rekey", json=packages[device])
    ]
    manifest.install(me, packages[me.device])
    return took
