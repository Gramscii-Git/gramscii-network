"""Finding the other devices on the wifi with multicast DNS, the way a Mac finds printers. An announcement says
only which network a device belongs to and its port: what it holds is asked over TLS, so nothing about the
models or the hardware is visible to someone else on the same wifi."""

import asyncio
import ipaddress
from collections.abc import Callable
from dataclasses import dataclass

import psutil
from zeroconf import IPVersion, ServiceStateChange, Zeroconf
from zeroconf.asyncio import AsyncServiceBrowser, AsyncServiceInfo, AsyncZeroconf

# A DNS-SD service name holds at most 15 characters.
SERVICE = "_gramscii-net._tcp.local."


def addresses() -> list[str]:
    """This device's IPv4 addresses on its networks, without loopback and link-local ones."""
    found = []
    for entries in psutil.net_if_addrs().values():
        for entry in entries:
            if entry.family.name != "AF_INET":
                continue
            address = ipaddress.ip_address(entry.address)
            if not (address.is_loopback or address.is_link_local):
                found.append(entry.address)
    return sorted(set(found))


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
    ):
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
        self.zeroconf = AsyncZeroconf(ip_version=IPVersion.V4Only)
        self.info = AsyncServiceInfo(
            self.service,
            f"{self.device}.{self.service}",
            port=self.port,
            properties={"device": self.device, **self.properties},
            server=f"gramscii-{self.device}.local.",
            parsed_addresses=addresses(),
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
