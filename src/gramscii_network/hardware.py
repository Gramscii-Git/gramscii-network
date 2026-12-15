"""What this device can give the network: memory for models, its accelerator, and disk for their files."""

import platform
import re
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


def available() -> int:
    """Memory free for a new program now, as the system counts it: what the owner's programs leave."""
    return psutil.virtual_memory().available


def disk_free(path: Path) -> int:
    """Free bytes now where the model files are kept."""
    return shutil.disk_usage(path).free


def disk_budget(free: int, held: int) -> int:
    """Disk the model files may take together: what is free now and what they already take, `held`."""
    return max(0, free + held - DISK_RESERVE)


def _run(*command: str) -> str:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def machine_name() -> str:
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


def gpu_use(accelerator: str, own: set[int]) -> tuple[float | None, int]:
    """How busy the accelerator is now, percent, None where it cannot be read; and the accelerator memory that
    programs other than the processes `own` take, bytes, read on NVIDIA only (elsewhere memory is shared)."""
    if accelerator == "metal":
        found = re.search(
            r'"Device Utilization %"=(\d+)', _run("ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator")
        )
        return (float(found.group(1)) if found else None), 0
    if accelerator != "cuda":
        return None, 0
    query = ("--format=csv,noheader,nounits",)
    gpus = [
        _numbers(line) for line in _run("nvidia-smi", "--query-gpu=utilization.gpu,memory.used", *query).splitlines()
    ]
    apps = [_numbers(line) for line in _run("nvidia-smi", "--query-compute-apps=pid,used_memory", *query).splitlines()]
    gpus, apps = [gpu for gpu in gpus if len(gpu) == 2], [app for app in apps if len(app) == 2]
    if not gpus:
        return None, 0
    ours = sum(used for pid, used in apps if pid in own)
    return float(max(busy for busy, _ in gpus)), max(0, sum(used for _, used in gpus) - ours) << 20


def _numbers(line: str) -> list[int]:
    """The whole numbers of a line of nvidia-smi's CSV; fewer when a field reads [N/A]."""
    return [int(field) for field in (field.strip() for field in line.split(",")) if field.isdigit()]


def detect() -> Hardware:
    memory = psutil.virtual_memory().total
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return Hardware(machine_name(), memory, "metal", _apple_gpu_memory(memory))
    if vram := _nvidia_memory():
        return Hardware(machine_name(), memory, "cuda", vram)
    return Hardware(machine_name(), memory, "cpu", memory)
