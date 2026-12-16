"""Finding llama-server, and installing it where it is missing: through Homebrew on a Mac that has it, otherwise from
llama.cpp's own releases on GitHub, the build for this system, checked against the sha256 digest GitHub gives for it.
`setup` runs it, so a computer needs nothing but the installer to join a network."""

import hashlib
import json
import platform
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from pathlib import Path

RELEASES = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"
FOLDER = Path.home() / ".local" / "share" / "gramscii-network" / "llama.cpp"  # where builds from GitHub go
CHUNK = 1 << 20


def installed() -> str | None:
    """The llama-server this program installed from GitHub, the newest, None when it installed none."""
    found = sorted(FOLDER.glob("*/**/llama-server"), key=lambda path: path.stat().st_mtime) if FOLDER.exists() else []
    return str(found[-1]) if found else None


def find(named: str = "llama-server") -> str | None:
    """llama-server as the settings name it, on the PATH or by its path, else the one this program installed."""
    return shutil.which(named) or installed()


def builds(system: str, machine: str, nvidia: bool) -> list[str]:
    """The endings of llama.cpp's release files this system runs, the first the one to install, and the runtime it
    needs beside it: Apple Silicon's Metal build; on Linux, the CUDA build and its runtime with an NVIDIA card, the
    processor's build otherwise."""
    machine = {"x86_64": "x64", "amd64": "x64", "aarch64": "arm64", "arm64": "arm64"}.get(machine.lower(), machine)
    if system == "Darwin":
        if machine != "arm64":
            raise SystemExit(
                "llama.cpp builds no Mac with an Intel processor: install it with `brew install llama.cpp`."
            )
        return ["-bin-macos-arm64.tar.gz"]
    if system == "Linux" and machine in ("x64", "arm64"):
        if nvidia and machine == "x64":
            return ["-bin-ubuntu-cuda-12.8-x64.tar.gz", "cudart-"]
        return [f"-bin-ubuntu-{machine}.tar.gz"]
    raise SystemExit(
        f"No build of llama.cpp for {system} on {machine}: install llama-server and name it in settings.toml."
    )


def choose(releases: list[dict], endings: list[str]) -> tuple[str, list[dict]]:
    """The newest release that has the build, and its files to fetch: the build and, for CUDA, its runtime."""
    build = endings[0]
    for release in releases:
        assets = release.get("assets", [])
        main = [asset for asset in assets if asset["name"].startswith("llama-") and asset["name"].endswith(build)]
        if not main:
            continue
        wanted = main[:1]
        if len(endings) > 1:
            runtime = [
                asset
                for asset in assets
                if asset["name"].startswith(endings[1]) and asset["name"].endswith(build.removeprefix("-bin"))
            ]
            if not runtime:
                continue
            wanted += runtime[:1]
        return release["tag_name"], wanted
    raise SystemExit(f"No release of llama.cpp has a build ending in {build}: install llama-server by hand.")


def fetch(asset: dict, into: Path) -> Path:
    """Downloads one release file, refused unless its sha256 is the digest GitHub gives for it."""
    digest = asset.get("digest") or ""
    if not digest.startswith("sha256:"):
        raise SystemExit(f"GitHub gives no sha256 for {asset['name']}: it is not installed unchecked.")
    path = into / asset["name"]
    hashing = hashlib.sha256()
    with urllib.request.urlopen(asset["browser_download_url"], timeout=60) as response, path.open("wb") as out:
        while chunk := response.read(CHUNK):
            hashing.update(chunk)
            out.write(chunk)
    if hashing.hexdigest() != digest.removeprefix("sha256:"):
        raise SystemExit(f"{asset['name']} does not match its sha256: nothing was installed.")
    return path


def unpack(archives: list[Path], into: Path) -> str:
    """Unpacks the archives into `into`, only plain files and folders within it, and returns llama-server's path."""
    into.mkdir(parents=True, exist_ok=True)
    for archive in archives:
        with tarfile.open(archive) as tar:
            tar.extractall(into, filter="data")
    found = [path for path in into.rglob("llama-server") if path.is_file()]
    if not found:
        raise SystemExit("The build of llama.cpp holds no llama-server: nothing was installed.")
    found[0].chmod(found[0].stat().st_mode | 0o111)
    return str(found[0])


def install() -> str:
    """Installs llama-server and returns the program to run: Homebrew's on a Mac that has Homebrew, else the build
    from llama.cpp's releases, under FOLDER."""
    system = platform.system()
    brew = shutil.which("brew")
    if system == "Darwin" and brew:
        print("Installing llama.cpp with Homebrew...")
        subprocess.run([brew, "install", "llama.cpp"], check=True)
        found = shutil.which("llama-server") or str(Path(brew).parent / "llama-server")
        if not Path(found).exists():
            raise SystemExit("Homebrew installed llama.cpp without llama-server: install it by hand.")
        return found
    endings = builds(system, platform.machine(), shutil.which("nvidia-smi") is not None)
    request = urllib.request.Request(RELEASES, headers={"Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        tag, assets = choose(json.load(response), endings)
    print(f"Installing llama.cpp {tag} from its releases on GitHub ({', '.join(a['name'] for a in assets)})...")
    with tempfile.TemporaryDirectory() as scratch:
        archives = [fetch(asset, Path(scratch)) for asset in assets]
        return unpack(archives, FOLDER / tag)


def ensure(named: str = "llama-server") -> str:
    """llama-server's path, installed first when it is nowhere to be found."""
    return find(named) or install()
