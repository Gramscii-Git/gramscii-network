"""The model files on this device and the llama-server processes that serve them. A model starts when a request
needs it and stops after IDLE seconds without one, so the owner gets the memory back."""

import asyncio
import fcntl
import hashlib
import os
import platform
import re
import shutil
import socket
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import psutil
from aiohttp import ClientError, ClientSession, ClientTimeout

from . import hardware
from .catalogue import DRAFT, SPECULATIVE, Model, Weights

IDLE = 300  # seconds a model stays loaded without requests, unless the settings say otherwise
START = 300  # seconds a model may take to load
AGAIN = 60  # seconds a model that could not load is not tried again, so each request does not start it anew
CONNECT = 10  # seconds to reach an address before trying the next one
# The options every llama-server is started with.
GIVEN = frozenset({"-m", "--alias", "--host", "--port", "-c", "-np", "-ngl"})
SEPARATE = "--no-kv-unified"  # each slot keeps a cache of its own, so one request cannot spend another's context
# A Mac that answers a request stays awake until it ends: a request a device took always finishes.
CAFFEINATE = shutil.which("caffeinate") if platform.system() == "Darwin" else None
PARENTLESS = 1  # signal Linux sends a llama-server when the agent that started it dies: SIGHUP


def _dies_with_parent() -> None:
    """In a llama-server about to start, on Linux: it stops when the agent that started it dies, however it dies."""
    import ctypes

    ctypes.CDLL(None, use_errno=True).prctl(1, PARENTLESS)  # PR_SET_PDEATHSIG


def orphans(models: Path) -> list[psutil.Process]:
    """The llama-servers serving a file of `models` whose agent is gone, as after it was killed or the computer lost
    power: they would hold their memory for ever. One whose parent is still a gramscii-network agent is not one."""
    found = []
    # The folder as the agent named it when it started them, and as it is once its links are followed.
    roots = tuple({str(models) + os.sep, str(models.resolve()) + os.sep})
    for process in psutil.process_iter(["cmdline", "ppid"]):
        try:
            args = process.info["cmdline"] or []
            if "-m" not in args[:-1] or not args[args.index("-m") + 1].startswith(roots):
                continue
            parent = psutil.Process(process.info["ppid"]) if process.info["ppid"] > 1 else None
            if parent is not None and any("gramscii" in part for part in parent.cmdline()):
                continue
            found.append(process)
        except (psutil.Error, OSError):
            continue
    return found


class Busy(Exception):
    """The models already serving requests leave no memory for this one."""


class Full(Exception):
    """The model's llama-server answers as many requests as it has slots."""


class Failed(Exception):
    """llama-server could not load the model."""


class Downloading(Exception):
    """Another process on this device is downloading the same file."""


WRITTEN = (".gguf", ".gguf.sha256", ".gguf.part", ".gguf.lock")  # what this program writes for a sha256


class Files:
    """Model files, each named by its sha256, so two models share a file only when they are the same weights, and
    checked against it once, then marked as verified."""

    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def path(self, weights: Weights) -> Path:
        return self.root / f"{weights.sha256}.gguf"

    def marker(self, weights: Weights) -> Path:
        """Written once the file's sha256 is checked."""
        return self.root / f"{weights.sha256}.gguf.sha256"

    def ready(self, weights: Weights) -> bool:
        path, marker = self.path(weights), self.marker(weights)
        return (
            path.exists()
            and path.stat().st_size == weights.bytes
            and marker.exists()
            and marker.read_text().strip() == weights.sha256
        )

    def complete(self, model: Model) -> bool:
        """Whether every file of the model, its draft model's included, is here and checked."""
        return all(self.ready(weights) for weights in model.files)

    def partial(self, weights: Weights) -> Path:
        """Where the file is written while it downloads."""
        return self.root / f"{weights.sha256}.gguf.part"

    def size(self, weights: Weights) -> int:
        """Bytes the model's file, or its unfinished download, takes here."""
        return sum(path.stat().st_size for path in (self.path(weights), self.partial(weights)) if path.exists())

    def downloading(self, weights: Weights) -> bool:
        return _locked(self.root / f"{weights.sha256}.gguf.lock")

    def delete(self, weights: Weights) -> None:
        """Deletes the model's file, its mark and its unfinished download. A llama-server that loaded the file keeps
        reading it until it stops."""
        for path in (self.path(weights), self.marker(weights), self.partial(weights)):
            path.unlink(missing_ok=True)

    def prune(self, removed: set[str]) -> list[str]:
        """Deletes what this program wrote for each sha256 in `removed`, its file, mark, unfinished download and lock,
        unless a download holds it; gives the names deleted. No other file here is touched: it is not this program's."""
        deleted = []
        for sha256 in sorted(removed):
            if _locked(self.root / f"{sha256}.gguf.lock"):
                continue
            for suffix in WRITTEN:
                path = self.root / f"{sha256}{suffix}"
                if path.is_file():
                    path.unlink()
                    deleted.append(path.name)
        return deleted

    def held(self, models: tuple[Model, ...]) -> int:
        """Bytes the files of `models` take on this device, the downloaded part of an unfinished one included."""
        total = 0
        for weights in {weights.sha256: weights for model in models for weights in model.files}.values():
            if self.ready(weights):
                total += weights.bytes
            elif self.partial(weights).exists():
                total += self.partial(weights).stat().st_size
        return total

    async def fetch(
        self,
        weights: Weights,
        session: ClientSession,
        url: str,
        progress: Callable[[int, int], None] | None = None,
        **options,
    ) -> None:
        """Downloads the model's file from `url` and keeps it only if its sha256 is the catalogue's. An interrupted
        download goes on from where it stopped, when the source serves the rest alone."""
        path, partial = self.path(weights), self.partial(weights)
        with path.with_name(path.name + ".lock").open("w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise Downloading(weights.file) from None
            if self.ready(weights):
                return
            if partial.exists() and partial.stat().st_size > weights.bytes:
                partial.unlink()
            digest, done = await asyncio.to_thread(_hashed, partial)
            if done < weights.bytes:
                headers = {"Range": f"bytes={done}-"} if done else {}
                timeout = ClientTimeout(total=None, sock_connect=CONNECT, sock_read=120)
                async with session.get(url, headers=headers, timeout=timeout, **options) as response:
                    response.raise_for_status()
                    if response.status != 206:  # the whole file came: start again
                        digest, done = hashlib.sha256(), 0
                    with partial.open("ab" if done else "wb") as out:
                        async for chunk in response.content.iter_chunked(1 << 20):
                            done += len(chunk)
                            if done > weights.bytes:  # the disk it would fill is the owner's
                                out.close()
                                partial.unlink()
                                raise ValueError(
                                    f"{weights.file}: the source sends more than its {weights.bytes} bytes"
                                )
                            digest.update(chunk)
                            out.write(chunk)
                            if progress:
                                progress(done, weights.bytes)
            if digest.hexdigest() != weights.sha256:
                partial.unlink()
                raise ValueError(f"{weights.file}: sha256 {digest.hexdigest()} is not the catalogue's {weights.sha256}")
            partial.replace(path)
            self.marker(weights).write_text(weights.sha256 + "\n")


def _locked(lock: Path) -> bool:
    """Whether a download holds `lock` now."""
    if not lock.exists():
        return False
    with lock.open("a") as held:
        try:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(held, fcntl.LOCK_UN)
        return False


def _hashed(partial: Path) -> tuple["hashlib._Hash", int]:
    """The sha256 of what an interrupted download already wrote, and its size."""
    digest, done = hashlib.sha256(), 0
    if partial.exists():
        with partial.open("rb") as written:
            while chunk := written.read(1 << 24):
                digest.update(chunk)
                done += len(chunk)
    return digest, done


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
    slots: int = 1  # requests it answers at once, which it says once loaded
    used: float = field(default_factory=time.monotonic)
    meter: psutil.Process | None = None  # measures the processor time this llama-server takes


def probe(binary: str) -> tuple[str, frozenset[str]]:
    """The version of the llama-server at `binary` and the options it knows; raises OSError when it does not run as
    one."""
    try:
        said = [
            subprocess.run([binary, option], capture_output=True, text=True, timeout=60)
            for option in ("--version", "--help")
        ]
    except subprocess.SubprocessError as failure:
        raise OSError(failure) from None
    version = re.search(r"^version: (.+)$", said[0].stdout + said[0].stderr, re.MULTILINE)
    if version is None:
        raise OSError(f"{binary} --version names no version")
    options = _options(said[1].stdout + said[1].stderr)
    if not GIVEN <= options:  # its help is not read as this program reads it, and no model's options would be known
        raise OSError(f"{binary} --help does not list {', '.join(sorted(GIVEN - options))}, as this program reads it")
    return version.group(1).strip(), options


def required(binary: str) -> tuple[str, frozenset[str]]:
    """The version and options of the llama-server at `binary`; stops the command, saying what to do, when it does not
    run as one."""
    try:
        return probe(binary)
    except OSError as failure:
        raise SystemExit(
            f"llama-server does not run as {binary!r} ({failure}): install llama.cpp, or name the program as"
            " llama_server in settings.toml."
        ) from None


def _options(listed: str) -> frozenset[str]:
    """The options a llama-server's help lists, each in the column that begins an entry, less those it says were
    removed: names in the descriptions are left out. The kinds of speculative decoding it lists beside --spec-type,
    as "a,b" or "[a|b]", are known as "--spec-type <kind>"."""
    known: set[str] = set()
    for entry in re.split(r"\n(?=-)", listed):
        if entry.startswith("-") and "has been removed" not in entry:
            column = re.split(r" {2,}(?=[^\s-])|\n", entry, maxsplit=1)[0]  # spaces before the description
            known |= set(re.findall(r"(?<![\w-])--?[a-z][a-z0-9-]*", column))
            if kinds := re.search(rf"(?<![\w-]){SPECULATIVE} \[?([a-z0-9-]+(?:[,|][a-z0-9-]+)+)", column):
                known |= {f"{SPECULATIVE} {kind}" for kind in re.split(r"[,|]", kinds.group(1))}
    return frozenset(known)


class Servers:
    """One llama-server per loaded model, within the device's memory budget."""

    def __init__(self, files: Files, budget: int, binary: str, logs: Path, shared: bool = True, idle: int = IDLE):
        self.files = files
        self.budget = budget
        self.binary = binary
        self.version, self.options = required(binary)
        self.logs = logs
        self.shared = shared  # the models take the memory the owner's programs use too: no graphics card of their own
        self.idle = idle
        self.running: dict[str, Running] = {}
        self.stopping: list[Running] = []  # stopped and not yet gone: their memory is still taken
        self.locks: dict[str, asyncio.Lock] = {}
        self.room = asyncio.Lock()  # one start at a time decides what memory it takes, and takes it
        self.owner_memory = 0  # accelerator memory the owner's programs take now, where it is apart (agent.measure)
        self.failed: dict[str, float] = {}  # model -> until when it is not started again, after it could not load
        self.awake: subprocess.Popen | None = None
        for orphan in orphans(files.root):
            try:
                orphan.kill()
            except psutil.Error:
                pass

    @property
    def active(self) -> int:
        return sum(server.active for server in self.running.values())

    def _stay_awake(self) -> None:
        """On a Mac, keeps it from sleeping while a request runs here, and lets it sleep again once none does."""
        if self.active and self.awake is None and CAFFEINATE:
            self.awake = subprocess.Popen(
                [CAFFEINATE, "-i", "-w", str(os.getpid())],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        elif not self.active and self.awake is not None:
            self.awake.terminate()
            try:
                self.awake.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.awake.kill()
            self.awake = None

    def pids(self) -> set[int]:
        return {server.process.pid for server in self.running.values()}

    def cpu(self) -> float:
        """Processor percent the llama-servers took since the last call, 100 for one whole processor."""
        total = 0.0
        for server in list(self.running.values()):
            try:
                total += server.meter.cpu_percent(None) if server.meter else 0.0
            except psutil.Error:
                continue
        return total

    def runs(self, model: Model) -> bool:
        """Whether this device's llama-server knows every option the model's arguments name."""
        return model.options <= self.options

    async def acquire(self, model: Model, queue: bool = True) -> str:
        """The address of a llama-server serving `model`, counted as busy until `release`. Raises Busy when the
        memory it needs is taken by models in use or still loading, Full, unless the request may `queue` behind the
        others, when every slot of the llama-server is taken, and Failed when the llama-server does not know an
        option of the model."""
        if not self.runs(model):
            unknown = ", ".join(sorted(model.options - self.options))
            raise Failed(f"llama-server {self.version} does not know {unknown}, which {model.name} needs: update it")
        if model.memory > self.budget:
            raise Failed(
                f"{model.name} needs {model.memory / 1e9:.1f} GB loaded, more than the {self.budget / 1e9:.1f} GB this"
                " device gives models"
            )
        if time.monotonic() < self.failed.get(model.name, 0):
            raise Failed(f"{model.name} could not load here less than {AGAIN} seconds ago")
        async with self.locks.setdefault(model.name, asyncio.Lock()):
            server = self.running.get(model.name)
            if server is None or server.process.returncode is not None:
                server = await self._start(model)
            elif server.active >= server.slots and not queue:
                raise Full(model.name)
            else:
                server.active += 1
            server.used = time.monotonic()
            self._stay_awake()
            return server.url

    def release(self, model: Model, url: str) -> None:
        """Ends a request `acquire` gave `url` for; the llama-server that answers at `url` may have stopped since."""
        server = self.running.get(model.name)
        if server is not None and server.url == url:
            server.active -= 1
            server.used = time.monotonic()
        self._stay_awake()

    async def _make_room(self, model: Model) -> None:
        """Stops idle models, the least recently used first, until `model` fits the budget and, where the models share
        the owner's memory, the memory free now; raises Busy when the models in use leave it no room."""

        def taken() -> int:
            return sum(server.model.memory for server in [*self.running.values(), *self.stopping])

        def short() -> bool:
            if taken() + model.memory > self.budget - self.owner_memory:
                return True
            return self.shared and hardware.available() < model.memory

        while short():
            idle = [server for server in self.running.values() if server.active == 0]
            if not idle:
                raise Busy(model.name)
            await self._stop(min(idle, key=lambda server: server.used))

    async def _start(self, model: Model) -> Running:
        """A new llama-server for `model`, counted as busy for the request that asked for it."""
        async with self.room:
            self.running.pop(model.name, None)
            await self._make_room(model)
            server = await self._spawn(model)
            self.running[model.name] = server
        try:
            await self._loaded(server)
        except Failed:
            self.failed[model.name] = time.monotonic() + AGAIN
            await self._stop(server)
            raise
        except BaseException:
            await self._stop(server)
            raise
        self.failed.pop(model.name, None)
        return server

    async def _spawn(self, model: Model) -> Running:
        port = _free_port()
        self.logs.mkdir(parents=True, exist_ok=True)
        path = self.logs / f"{model.name}.log"
        if path.exists():  # each start writes a log of its own; the one before stays beside it, and no older one
            path.replace(path.with_name(f"{model.name}.log.1"))
        with path.open("wb") as log:
            process = await asyncio.create_subprocess_exec(
                self.binary,
                "-m",
                str(self.files.path(model.weights)),
                # Answers name the model by its catalogue name, never by the path of its file on this device.
                "--alias",
                model.name,
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                # Every slot has the whole context of the entry, in a cache of its own where llama-server can keep
                # them apart: a request never runs out of context because others run beside it.
                "-c",
                str(model.context * model.slots),
                "-np",
                str(model.slots),
                *((SEPARATE,) if SEPARATE in self.options else ()),
                "-ngl",
                "999",
                # The prompts llama-server keeps in memory besides its slots are not in the model's memory: none.
                *(("--cache-ram", "0") if "--cache-ram" in self.options else ()),
                *model.launch,
                *((DRAFT, str(self.files.path(model.draft))) if model.draft else ()),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                preexec_fn=_dies_with_parent if platform.system() == "Linux" else None,
            )
        try:
            meter = psutil.Process(process.pid)
            meter.cpu_percent(None)
        except psutil.Error:  # it stopped at once: _loaded says so
            meter = None
        # Busy from the start: while it loads, its memory is taken and neither another start nor the reaper stops it.
        return Running(model, process, f"http://127.0.0.1:{port}", active=1, meter=meter)

    async def _loaded(self, server: Running) -> None:
        """Waits until llama-server has loaded the model, then reads how many requests it answers at once."""
        deadline = time.monotonic() + START
        async with ClientSession(timeout=ClientTimeout(total=5)) as session:
            while time.monotonic() < deadline:
                if server.process.returncode is not None:
                    log = self.logs / f"{server.model.name}.log"
                    raise Failed(f"llama-server stopped while loading {server.model.name}: see {log}")
                try:
                    async with session.get(f"{server.url}/health") as response:
                        if response.status == 200:
                            break
                except ClientError:
                    pass
                await asyncio.sleep(0.5)
            else:
                raise Failed(f"{server.model.name} did not load within {START} seconds")
            try:
                async with session.get(f"{server.url}/props") as response:
                    slots = (await response.json())["total_slots"]
            except (ClientError, ValueError, KeyError, TypeError) as wrong:
                raise Failed(
                    f"llama-server did not say how many requests {server.model.name} takes: {wrong!r}"
                ) from None
        if not isinstance(slots, int) or isinstance(slots, bool) or slots < 1:
            raise Failed(f"llama-server says {server.model.name} takes {slots!r} requests at once")
        server.slots = slots

    async def _stop(self, server: Running) -> None:
        """Stops a llama-server; its memory counts as taken until its process is gone."""
        if self.running.get(server.model.name) is server:
            del self.running[server.model.name]
        self.stopping.append(server)
        try:
            if server.process.returncode is None:
                server.process.terminate()
                try:
                    await asyncio.wait_for(server.process.wait(), 20)
                except TimeoutError:
                    server.process.kill()
                    await server.process.wait()
        finally:
            self.stopping.remove(server)
            self._stay_awake()

    async def reap(self) -> None:
        """Stops the models idle for `idle` seconds; runs for ever."""
        while True:
            await asyncio.sleep(15)
            now = time.monotonic()
            for server in list(self.running.values()):
                if server.active == 0 and now - server.used > self.idle:
                    await self._stop(server)

    async def close(self) -> None:
        for server in list(self.running.values()):
            await self._stop(server)
        self._stay_awake()
