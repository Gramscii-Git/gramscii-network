"""The model files on this device and the llama-server processes that serve them. A model starts when a request
needs it and stops after IDLE seconds without one, so the owner gets the memory back."""

import asyncio
import fcntl
import hashlib
import socket
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from aiohttp import ClientError, ClientSession, ClientTimeout

from .catalogue import Model

IDLE = 300  # seconds a model stays loaded without requests
START = 300  # seconds a model may take to load


class Busy(Exception):
    """The models already serving requests leave no memory for this one."""


class Downloading(Exception):
    """Another process on this device is downloading the same file."""


class Files:
    """Model files, each checked against its sha256 once and then marked as verified."""

    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def path(self, model: Model) -> Path:
        return self.root / model.file

    def ready(self, model: Model) -> bool:
        path = self.path(model)
        marker = path.with_name(path.name + ".sha256")
        return (
            path.exists()
            and path.stat().st_size == model.bytes
            and marker.exists()
            and marker.read_text().strip() == model.sha256
        )

    def held(self, models: tuple[Model, ...]) -> int:
        """Bytes of the catalogue's files already on this device."""
        return sum(model.bytes for model in models if self.ready(model))

    async def fetch(
        self,
        model: Model,
        session: ClientSession,
        url: str,
        progress: Callable[[int, int], None] | None = None,
        **options,
    ) -> None:
        """Downloads the model's file from `url` and keeps it only if its sha256 is the catalogue's."""
        path = self.path(model)
        partial = path.with_name(path.name + ".part")
        with path.with_name(path.name + ".lock").open("w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise Downloading(model.name) from None
            if self.ready(model):
                return
            digest = hashlib.sha256()
            done = 0
            async with session.get(url, timeout=ClientTimeout(total=None, sock_read=120), **options) as response:
                response.raise_for_status()
                with partial.open("wb") as out:
                    async for chunk in response.content.iter_chunked(1 << 20):
                        digest.update(chunk)
                        out.write(chunk)
                        done += len(chunk)
                        if progress:
                            progress(done, model.bytes)
            if digest.hexdigest() != model.sha256:
                partial.unlink()
                raise ValueError(f"{model.file}: sha256 {digest.hexdigest()} is not the catalogue's {model.sha256}")
            partial.replace(path)
            path.with_name(path.name + ".sha256").write_text(model.sha256 + "\n")


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@dataclass
class Running:
    model: Model
    process: asyncio.subprocess.Process
    url: str
    active: int = 0
    used: float = field(default_factory=time.monotonic)


class Servers:
    """One llama-server per loaded model, within the device's memory budget."""

    def __init__(self, files: Files, budget: int, binary: str, logs: Path):
        self.files = files
        self.budget = budget
        self.binary = binary
        self.logs = logs
        self.running: dict[str, Running] = {}
        self.locks: dict[str, asyncio.Lock] = {}

    @property
    def active(self) -> int:
        return sum(server.active for server in self.running.values())

    async def acquire(self, model: Model) -> str:
        """The address of a llama-server serving `model`, counted as busy until `release`."""
        async with self.locks.setdefault(model.name, asyncio.Lock()):
            server = self.running.get(model.name)
            if server is None or server.process.returncode is not None:
                server = await self._start(model)
            server.active += 1
            server.used = time.monotonic()
            return server.url

    def release(self, model: Model) -> None:
        server = self.running.get(model.name)
        if server is not None:
            server.active -= 1
            server.used = time.monotonic()

    async def _make_room(self, model: Model) -> None:
        def taken() -> int:
            return sum(server.model.memory for server in self.running.values())

        while taken() + model.memory > self.budget:
            idle = [server for server in self.running.values() if server.active == 0]
            if not idle:
                raise Busy(model.name)
            await self._stop(min(idle, key=lambda server: server.used))

    async def _start(self, model: Model) -> Running:
        self.running.pop(model.name, None)
        await self._make_room(model)
        port = _free_port()
        self.logs.mkdir(parents=True, exist_ok=True)
        with (self.logs / f"{model.name}.log").open("ab") as log:
            process = await asyncio.create_subprocess_exec(
                self.binary,
                "-m",
                str(self.files.path(model)),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "-c",
                str(model.context),
                "-ngl",
                "999",
                *model.flags,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=log,
                stderr=log,
            )
        server = Running(model, process, f"http://127.0.0.1:{port}")
        self.running[model.name] = server
        deadline = time.monotonic() + START
        async with ClientSession(timeout=ClientTimeout(total=5)) as session:
            while time.monotonic() < deadline:
                if process.returncode is not None:
                    await process.wait()
                    self.running.pop(model.name, None)
                    raise RuntimeError(f"llama-server stopped while loading {model.name}: see {log.name}")
                try:
                    async with session.get(f"{server.url}/health") as response:
                        if response.status == 200:
                            return server
                except ClientError:
                    pass
                await asyncio.sleep(0.5)
        await self._stop(server)
        raise RuntimeError(f"{model.name} did not load within {START} seconds")

    async def _stop(self, server: Running) -> None:
        self.running.pop(server.model.name, None)
        if server.process.returncode is None:
            server.process.terminate()
            try:
                await asyncio.wait_for(server.process.wait(), 20)
            except TimeoutError:
                server.process.kill()
                await server.process.wait()

    async def reap(self) -> None:
        """Stops the models idle for IDLE seconds; runs for ever."""
        while True:
            await asyncio.sleep(15)
            now = time.monotonic()
            for server in list(self.running.values()):
                if server.active == 0 and now - server.used > IDLE:
                    await self._stop(server)

    async def close(self) -> None:
        for server in list(self.running.values()):
            await self._stop(server)
