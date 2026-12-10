"""What this device can give the network: memory for models, its accelerator, and disk for their files."""

import platform
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import psutil

GIB = 1 << 30
# Disk always left free on the device, beyond the model files.
DISK_RESERVE = 10 * GIB


@dataclass(frozen=True)
class Hardware:
    name: str
    memory: int  # total memory, bytes
    accelerator: str  # "metal", "cuda" or "cpu"
    accelerator_memory: int  # memory the accelerator may use, bytes
    disk_free: int  # free bytes where the model files are kept


def owner_reserve(memory: int) -> int:
    """Memory always left to the owner's own programs."""
    return max(6 * GIB, memory // 4)


def memory_budget(hardware: Hardware, max_memory: int | None) -> int:
    """Memory the loaded models may take together."""
    if hardware.accelerator == "cuda":
        budget = hardware.accelerator_memory - GIB
    else:
        budget = min(hardware.accelerator_memory, hardware.memory - owner_reserve(hardware.memory))
    if max_memory is not None:
        budget = min(budget, max_memory)
    return max(0, budget)


def disk_budget(hardware: Hardware, held: int) -> int:
    """Disk the model files may take together, counting the files already here."""
    return max(0, hardware.disk_free + held - DISK_RESERVE)


def _run(*command: str) -> str:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _name() -> str:
    if platform.system() == "Darwin":
        return _run("scutil", "--get", "ComputerName") or platform.node()
    return platform.node()


def _apple_gpu_memory(memory: int) -> int:
    # macOS lets the GPU wire about two thirds of memory up to 36 GiB and three quarters above, unless
    # the owner set iogpu.wired_limit_mb.
    limit = _run("sysctl", "-n", "iogpu.wired_limit_mb")
    if limit.isdigit() and int(limit) > 0:
        return int(limit) << 20
    return memory * 3 // 4 if memory > 36 * GIB else memory * 2 // 3


def _nvidia_memory() -> int:
    lines = _run("nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits").splitlines()
    return sum(int(line) << 20 for line in lines if line.strip().isdigit())


def detect(models_dir: Path) -> Hardware:
    memory = psutil.virtual_memory().total
    models_dir.mkdir(parents=True, exist_ok=True)
    disk_free = shutil.disk_usage(models_dir).free
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return Hardware(_name(), memory, "metal", _apple_gpu_memory(memory), disk_free)
    if vram := _nvidia_memory():
        return Hardware(_name(), memory, "cuda", vram, disk_free)
    return Hardware(_name(), memory, "cpu", memory, disk_free)
