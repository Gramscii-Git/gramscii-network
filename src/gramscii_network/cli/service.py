"""The service command: runs `gramscii-network start` as a service of this user, which the system starts at login and
starts again when it stops, with launchd on a Mac and systemd on Linux."""

import os
import platform
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path

from .. import identity

LABEL = "com.gramscii.network"  # launchd's name for the service
UNIT = "gramscii-network.service"  # systemd's
AGAIN = 10  # seconds before the system starts again a device that stopped


def program() -> str:
    """The gramscii-network the service runs: the one running now, or the one on the PATH."""
    running = Path(sys.argv[0])
    if running.name == "gramscii-network" and running.exists():
        return str(running.resolve())
    found = shutil.which("gramscii-network")
    if found is None:
        raise SystemExit("gramscii-network is not on the PATH: install it with `uv tool install` first.")
    return found


def environment(root: Path) -> dict[str, str]:
    """What the service needs to find: this device's folder, and llama-server, whose folder goes on the PATH the
    system gives services, which is shorter than a terminal's."""
    llama = identity.settings(root).llama_server if (root / "settings.toml").exists() else "llama-server"
    found = shutil.which(llama)
    folders = [str(Path(found).parent)] if found else []
    folders += ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin"]
    return {"GRAMSCII_NETWORK_HOME": str(root), "PATH": ":".join(dict.fromkeys(folders))}


def launchd(root: Path) -> tuple[Path, bytes]:
    """The launchd agent: started at login and again after it stops, its output in logs/service.log."""
    plist = {
        "Label": LABEL,
        "ProgramArguments": [program(), "start", "--log"],
        "EnvironmentVariables": environment(root),
        "RunAtLoad": True,
        "KeepAlive": True,
        "ThrottleInterval": AGAIN,
        "ProcessType": "Interactive",
        "StandardOutPath": str(root / "logs" / "service.log"),
        "StandardErrorPath": str(root / "logs" / "service.log"),
    }
    return Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist", plistlib.dumps(plist)


def systemd(root: Path) -> tuple[Path, bytes]:
    """The systemd user unit: started at login and again after it fails."""
    variables = "\n".join(f'Environment="{key}={value}"' for key, value in environment(root).items())
    unit = f"""[Unit]
Description=Gramscii Network: this device in its network
Wants=network-online.target
After=network-online.target

[Service]
ExecStart={program()} start --log
Restart=on-failure
RestartSec={AGAIN}
{variables}

[Install]
WantedBy=default.target
"""
    return Path.home() / ".config" / "systemd" / "user" / UNIT, unit.encode()


def _run(*command: str, check: bool = True) -> None:
    try:
        subprocess.run(command, check=check, capture_output=True, text=True, timeout=30)
    except subprocess.CalledProcessError as failure:
        said = (failure.stderr or failure.stdout).strip()
        raise SystemExit(f"`{' '.join(command)}` failed: {said}") from None


def service(args) -> None:
    root = identity.home()
    identity.load(root)  # a device in no network has nothing to run
    mac = platform.system() == "Darwin"
    path, content = launchd(root) if mac else systemd(root)
    domain = f"gui/{os.getuid()}"
    if args.action == "remove":
        if mac:
            _run("launchctl", "bootout", f"{domain}/{LABEL}", check=False)
        else:
            _run("systemctl", "--user", "disable", "--now", UNIT, check=False)
        path.unlink(missing_ok=True)
        print("gramscii-network no longer runs as a service of this user.")
        return
    (root / "logs").mkdir(parents=True, exist_ok=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    identity.store(path, content, secret=False)
    if mac:
        _run("launchctl", "bootout", f"{domain}/{LABEL}", check=False)  # the one installed before, if any
        _run("launchctl", "bootstrap", domain, str(path))
    else:
        _run("systemctl", "--user", "daemon-reload")
        _run("systemctl", "--user", "enable", UNIT)
        _run("systemctl", "--user", "restart", UNIT)
    print(f"gramscii-network runs as a service of this user ({path}): started at login, and again after it stops.")
    print(f"Its log: {root / 'logs' / 'agent.log'}. Stop it for good with `gramscii-network service remove`.")
    if not mac:
        print("To keep it running while nobody is logged in: `loginctl enable-linger`.")
