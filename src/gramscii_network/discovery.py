"""Finding the other devices on the wifi with multicast DNS, the way a Mac finds printers. An announcement says
only which network a device belongs to and its port: what it holds is asked over TLS, so nothing about the
models or the hardware is visible to someone else on the same wifi."""

import asyncio
import ipaddress
import socket
from collections.abc import Callable
from dataclasses import dataclass

import psutil
from zeroconf import InterfaceChoice, IPVersion, ServiceStateChange, Zeroconf
from zeroconf.asyncio import AsyncServiceBrowser, AsyncServiceInfo, AsyncZeroconf

# A DNS-SD service name holds at most 15 characters.
SERVICE = "_gramscii-net._tcp.local."
# A computer in no network yet asking to join one: it says only its name, which the devices of a network show their
# owners so one of them lets it in with `admit`. It holds no network's secret and nothing travels on it.
KNOCK = "_gramscii-knock._tcp.local."


def addresses(subnets: tuple = ()) -> list[str]:
    """This device's IPv4 addresses on its networks, without loopback and link-local ones, and only those within
    `subnets` when the settings name some: first the one it sends from towards other networks, which the devices
    around it reach, then the others, such as a VPN's or a container bridge's, which they may not."""
    found = set()
    for entries in psutil.net_if_addrs().values():
        for entry in entries:
            if entry.family.name != "AF_INET":
                continue
            address = ipaddress.ip_address(entry.address)
            if address.is_loopback or address.is_link_local:
                continue
            if not subnets or any(address in subnet for subnet in subnets):
                found.add(entry.address)
    first = _outward()
    return sorted(found, key=lambda address: (address != first, address))


def _outward() -> str | None:
    """The address this device sends from towards other networks, None without a route there. Nothing is sent."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("192.0.2.1", 9))  # TEST-NET-1: routed as any other network, and no one's
        except OSError:
            return None
        return probe.getsockname()[0]


@dataclass(frozen=True)
class Seen:
    device: str
    addresses: tuple[str, ...]
    port: int


def _text(properties: dict, key: bytes) -> str:
    value = properties.get(key)
    return value.decode() if isinstance(value, bytes) else ""


async def resolve(zeroconf: Zeroconf, service: str, name: str) -> AsyncServiceInfo | None:
    info = AsyncServiceInfo(service, name)
    return info if await info.async_request(zeroconf, 3000) else None


class Announcer:
    """Announces one service and reports the devices of the same network as they come and go."""

    def __init__(
        self,
        service: str,
        device: str,
        port: int,
        properties: dict[str, str],
        network: str | None,
        changed: Callable[[str, Seen | None], None],
        subnets: tuple = (),
        elsewhere: Callable[[str], None] | None = None,
    ):
        self.subnets = subnets
        self.elsewhere = elsewhere  # told of a device announcing the same service for another network
        self.service = service
        self.device = device
        self.port = port
        self.properties = properties
        self.network = network
        self.changed = changed
        self.zeroconf: AsyncZeroconf | None = None
        self.info: AsyncServiceInfo | None = None
        self.browser: AsyncServiceBrowser | None = None
        self.tasks: set[asyncio.Task] = set()

    async def start(self) -> None:
        """Announces the service on this device's addresses now, only on those within the subnets when the settings
        name some."""
        own = addresses(self.subnets)
        if self.subnets and not own:  # on none of the networks the settings name now: neither seen nor seeing
            return
        interfaces = own if self.subnets else InterfaceChoice.All
        self.zeroconf = AsyncZeroconf(interfaces=interfaces, ip_version=IPVersion.V4Only)
        self.info = AsyncServiceInfo(
            self.service,
            f"{self.device}.{self.service}",
            port=self.port,
            properties={"device": self.device, **self.properties},
            server=f"gramscii-{self.device}.local.",
            parsed_addresses=own,
        )
        await self.zeroconf.async_register_service(self.info)
        self.browser = AsyncServiceBrowser(self.zeroconf.zeroconf, [self.service], handlers=[self._handle])

    def _handle(self, zeroconf: Zeroconf, service_type: str, name: str, state_change: ServiceStateChange) -> None:
        task = asyncio.get_running_loop().create_task(self._update(zeroconf, service_type, name, state_change))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def _update(self, zeroconf: Zeroconf, service_type: str, name: str, state_change: ServiceStateChange) -> None:
        device = name.removesuffix(f".{service_type}")
        if device == self.device:
            return
        if state_change is ServiceStateChange.Removed:
            self.changed(device, None)
            return
        info = await resolve(zeroconf, service_type, name)
        if info is None or info.port is None:
            return
        if self.network is not None and _text(info.properties, b"network") != self.network:
            if self.elsewhere is not None:
                self.elsewhere(device)
            return
        self.changed(device, Seen(device, tuple(info.parsed_addresses(IPVersion.V4Only)), info.port))

    async def stop(self) -> None:
        if self.browser:
            await self.browser.async_cancel()
        if self.zeroconf:
            if self.info:
                await self.zeroconf.async_unregister_service(self.info)
            await self.zeroconf.async_close()
        for task in list(self.tasks):
            task.cancel()


async def browse(service: str, seconds: float) -> list[tuple[str, AsyncServiceInfo]]:
    """Every service of this type answering within `seconds`, with its name."""
    zeroconf = AsyncZeroconf(ip_version=IPVersion.V4Only)
    names: set[str] = set()

    def seen(zeroconf: Zeroconf, service_type: str, name: str, state_change: ServiceStateChange) -> None:
        if state_change is not ServiceStateChange.Removed:
            names.add(name)

    browser = AsyncServiceBrowser(zeroconf.zeroconf, [service], handlers=[seen])
    try:
        await asyncio.sleep(seconds)
        found = []
        for name in sorted(names):
            info = await resolve(zeroconf.zeroconf, service, name)
            if info is not None and info.port is not None and info.parsed_addresses(IPVersion.V4Only):
                found.append((name, info))
        return found
    finally:
        await browser.async_cancel()
        await zeroconf.async_close()


class Knocks:
    """Watches the computers that ask to join a network on the wifi, and reports each as it comes and goes: `changed`
    gets its knock's id and its name, or None when it stopped asking. A name that is not 1 to 64 printable characters,
    which a terminal or a notification could take for commands, is left aside."""

    def __init__(self, changed: Callable[[str, str | None], None]):
        self.changed = changed
        self.zeroconf: AsyncZeroconf | None = None
        self.browser: AsyncServiceBrowser | None = None
        self.tasks: set[asyncio.Task] = set()

    async def start(self, zeroconf: AsyncZeroconf) -> None:
        self.zeroconf = zeroconf
        self.browser = AsyncServiceBrowser(zeroconf.zeroconf, [KNOCK], handlers=[self._handle])

    def _handle(self, zeroconf: Zeroconf, service_type: str, name: str, state_change: ServiceStateChange) -> None:
        task = asyncio.get_running_loop().create_task(self._update(zeroconf, service_type, name, state_change))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def _update(self, zeroconf: Zeroconf, service_type: str, name: str, state_change: ServiceStateChange) -> None:
        knock = name.removesuffix(f".{service_type}")
        if state_change is ServiceStateChange.Removed:
            self.changed(knock, None)
            return
        info = await resolve(zeroconf, service_type, name)
        said = knocker(info.properties) if info is not None else None
        if said is not None:
            self.changed(knock, said)

    async def stop(self) -> None:
        if self.browser:
            await self.browser.async_cancel()
        for task in list(self.tasks):
            task.cancel()


def knocker(properties: dict) -> str | None:
    """The name a knock gives, None when it is not one a device could have, or when it starts with a dash, which a
    command it reaches could take for an option."""
    name = _text(properties, b"name")
    return name if 0 < len(name) <= 64 and name.isprintable() and not name.startswith("-") else None


class Knock:
    """This computer asking to join a network: announced until it is let in or gives up."""

    def __init__(self, knock: str, name: str):
        self.knock = knock
        self.name = name
        self.zeroconf: AsyncZeroconf | None = None
        self.info: AsyncServiceInfo | None = None

    async def start(self) -> None:
        self.zeroconf = AsyncZeroconf(ip_version=IPVersion.V4Only)
        self.info = AsyncServiceInfo(
            KNOCK,
            f"{self.knock}.{KNOCK}",
            port=9,  # nothing listens: a knock is only seen
            properties={"name": self.name},
            server=f"gramscii-{self.knock}.local.",
            parsed_addresses=addresses() or ["127.0.0.1"],
        )
        await self.zeroconf.async_register_service(self.info)

    async def stop(self) -> None:
        if self.zeroconf:
            if self.info:
                await self.zeroconf.async_unregister_service(self.info)
            await self.zeroconf.async_close()
