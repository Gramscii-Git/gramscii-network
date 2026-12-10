"""The commands as the owner types them."""

import sys

import pytest

from gramscii_network import cli, hardware, identity, manifest


def run(monkeypatch, *words: str) -> None:
    monkeypatch.setattr(sys, "argv", ["gramscii-network", *words])
    cli.main()


def test_create_declares_this_computer_under_its_own_name(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GRAMSCII_NETWORK_HOME", str(tmp_path / "home"))
    run(monkeypatch, "create", "casa")
    me = identity.load(tmp_path / "home")
    entry = manifest.load(me.root).get(me.device)
    assert (me.network, entry.kind, entry.name) == ("casa", "computer", hardware.machine_name())
    run(monkeypatch, "devices")
    assert hardware.machine_name() in capsys.readouterr().out


def test_phone_asks_to_start_the_computer_before_it_has_a_certificate_for_phones(tmp_path, monkeypatch):
    monkeypatch.setenv("GRAMSCII_NETWORK_HOME", str(tmp_path / "home"))
    run(monkeypatch, "create", "casa")
    with pytest.raises(SystemExit, match="Start this computer first"):
        run(monkeypatch, "phone")


def test_phone_sends_the_phone_to_an_address_its_certificate_vouches_for(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GRAMSCII_NETWORK_HOME", str(tmp_path / "home"))
    run(monkeypatch, "create", "casa")
    identity.phone_authority(identity.load(tmp_path / "home"))  # as the computer's first start makes it
    monkeypatch.setattr(cli.network, "addresses", lambda: ["100.101.102.103", "192.168.1.5"])  # a VPN's first
    run(monkeypatch, "phone")
    printed = capsys.readouterr().out
    assert "http://192.168.1.5:8473" in printed and "https://192.168.1.5:8472" in printed and "100.101" not in printed
