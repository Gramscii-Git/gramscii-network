"""setup's parts: llama-server found or installed from llama.cpp's releases, settings pointed at it, notifications
bounded, and the computers that knock on the wifi as a device of the network sees them."""

import hashlib
import io
import tarfile

import pytest

from gramscii_network import desktop, discovery, identity, llama
from gramscii_network.cli.setup import point

RELEASES = [
    {"tag_name": "v1.2.0", "assets": [{"name": "nightly-tag.txt"}]},  # a release without builds is passed over
    {
        "tag_name": "b200",
        "assets": [
            {"name": f"llama-b200-bin-{build}.tar.gz", "digest": "sha256:aa"}
            for build in ("macos-arm64", "ubuntu-x64", "ubuntu-vulkan-x64", "ubuntu-arm64", "ubuntu-cuda-12.8-x64")
        ],
    },
    {
        "tag_name": "b199",
        "assets": [
            {"name": "llama-b199-bin-ubuntu-cuda-12.8-x64.tar.gz"},
            {"name": "cudart-llama-b199-bin-ubuntu-cuda-12.8-x64.tar.gz"},
        ],
    },
]


def test_each_system_gets_its_own_build_and_cuda_its_runtime_beside_it():
    assert llama.builds("Darwin", "arm64", False) == ["-bin-macos-arm64.tar.gz"]
    assert llama.builds("Linux", "x86_64", False) == ["-bin-ubuntu-x64.tar.gz"]
    assert llama.builds("Linux", "aarch64", False) == ["-bin-ubuntu-arm64.tar.gz"]
    with pytest.raises(SystemExit, match="Intel"):
        llama.builds("Darwin", "x86_64", False)
    assert llama.choose(RELEASES, llama.builds("Linux", "x86_64", False)) == (
        "b200",
        [{"name": "llama-b200-bin-ubuntu-x64.tar.gz", "digest": "sha256:aa"}],
    )
    tag, assets = llama.choose(RELEASES, llama.builds("Linux", "x86_64", True))
    # b200 has the CUDA build without its runtime: the newest release with both
    assert tag == "b199" and [asset["name"] for asset in assets] == [
        "llama-b199-bin-ubuntu-cuda-12.8-x64.tar.gz",
        "cudart-llama-b199-bin-ubuntu-cuda-12.8-x64.tar.gz",
    ]
    with pytest.raises(SystemExit):
        llama.choose(RELEASES[:1], llama.builds("Darwin", "arm64", False))


def _archive(path, members: dict[str, bytes]) -> None:
    with tarfile.open(path, "w:gz") as tar:
        for name, content in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))


def test_a_build_is_installed_only_when_it_matches_its_digest_and_only_within_its_folder(tmp_path, monkeypatch):
    archive = tmp_path / "llama-b200-bin-macos-arm64.tar.gz"
    _archive(archive, {"llama-b200/llama-server": b"#!/bin/sh\n", "llama-b200/libggml.dylib": b"lib"})
    right = "sha256:" + hashlib.sha256(archive.read_bytes()).hexdigest()
    asset = {"name": archive.name, "browser_download_url": archive.as_uri()}
    down = tmp_path / "down"
    down.mkdir()
    for digest in (None, "sha256:" + "0" * 64):
        with pytest.raises(SystemExit):
            llama.fetch(asset | {"digest": digest}, down)
    fetched = llama.fetch(asset | {"digest": right}, down)
    monkeypatch.setattr(llama, "FOLDER", tmp_path / "llama.cpp")
    program = llama.unpack([fetched], llama.FOLDER / "b200")
    assert program.endswith("b200/llama-b200/llama-server") and llama.installed() == program
    assert llama.find("no-such-llama-server-here") == program  # the one installed, when the PATH has none
    evil = tmp_path / "evil.tar.gz"
    _archive(evil, {"../outside": b"x", "llama-server": b"x"})
    with pytest.raises(tarfile.TarError):
        llama.unpack([evil], tmp_path / "inside")
    assert not (tmp_path / "outside").exists()


def test_settings_name_llama_server_by_its_path_only_where_the_path_does_not_lead_to_it(tmp_path, monkeypatch):
    monkeypatch.setattr(llama.shutil, "which", lambda name: "/bin/sh" if name == "sh" else None)  # a PATH without it
    root = tmp_path / "home"
    root.mkdir()
    identity.store(root / "settings.toml", identity.SETTINGS.encode(), secret=False)
    point(root, "/opt/somewhere/llama-server")
    assert identity.settings(root).llama_server == "/opt/somewhere/llama-server"
    point(root, "/elsewhere/llama-server")  # named by a path that does not exist: named anew
    assert identity.settings(root).llama_server == "/elsewhere/llama-server"
    identity.store(root / "settings.toml", identity.SETTINGS.replace("llama-server", "sh").encode(), secret=False)
    point(root, "/opt/somewhere/llama-server")  # sh is on the PATH: left as it is
    assert identity.settings(root).llama_server == "sh"


def test_notifications_carry_the_text_as_an_argument_and_are_bounded(monkeypatch):
    started = []
    monkeypatch.setattr(desktop.subprocess, "Popen", lambda command, **_: started.append(command))
    monkeypatch.setattr(desktop.platform, "system", lambda: "Darwin")
    notifier = desktop.Notifier()
    said = '-edo shell script "touch /tmp/owned"--'  # a text that would be osascript's -e without `--`
    assert notifier.notify(said)
    assert started[0][-2:] == ["--", said] and all(said not in part for part in started[0][:-1])
    for _ in range(desktop.HOURLY * 2):
        notifier.notify("again")
    assert len(started) == desktop.HOURLY
    notifier.sent = [moment - 3600 for moment in notifier.sent]  # an hour later
    assert notifier.notify("later")


def test_a_knock_gives_a_name_a_device_could_have_or_nothing():
    assert discovery.knocker({b"name": b"Mac di Luca"}) == "Mac di Luca"
    for name in (b"", b"\x1b[2Jboom", b"x" * 65, None, b'-edo shell script "x"--'):
        assert discovery.knocker({b"name": name}) is None
