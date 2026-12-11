"""The commands as the owner types them."""

import asyncio
import datetime
import json
import sys
import textwrap

import pytest
from conftest import STAND_IN

from gramscii_network import catalogue, cli, hardware, identity, manifest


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


async def test_add_drafts_with_draft_simple_unless_the_arguments_name_a_draft_kind(tmp_path, monkeypatch, fake_hub):
    monkeypatch.setenv("GRAMSCII_NETWORK_HOME", str(tmp_path / "home"))
    run(monkeypatch, "create", "casa")
    for name, arguments in (("simple", ()), ("heads", ("--arg=--spec-type=draft-mtp",))):
        words = ("add", "example/tiny-GGUF", "--file", "tiny-Q4_K_M.gguf", "--name", name, *arguments)
        await asyncio.to_thread(
            run, monkeypatch, *words, "--draft", "example/tiny-GGUF", "--draft-file", "small-Q8_0.gguf"
        )
    flags = {model.name: model.flags for model in catalogue.load(tmp_path / "home").models}
    assert flags == {"simple": ("--spec-type", "draft-simple"), "heads": ("--spec-type", "draft-mtp")}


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


def test_connect_gives_each_agent_its_settings_for_this_device_s_gateway(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GRAMSCII_NETWORK_HOME", str(tmp_path / "home"))
    run(monkeypatch, "create", "casa")
    moment = datetime.datetime.now(datetime.UTC).strftime(catalogue.MOMENT)
    url = f"{catalogue.HUB}/example/chat-GGUF/resolve/{'0' * 40}/chat-Q4_K_M.gguf"
    chat = catalogue.Model("chat", url, "0" * 64, 1 << 30, 32768, 0, (), moment)
    coder = catalogue.Model("coder", url.replace("chat", "coder"), "1" * 64, 1 << 30, 65536, 0, (), moment)
    catalogue.save(tmp_path / "home", catalogue.Catalogue(()).put(chat).put(coder))
    monkeypatch.setattr(cli.agents, "gateway", lambda root, path, sent=None: None)  # the agent does not run
    capsys.readouterr()
    run(monkeypatch, "connect")
    printed = capsys.readouterr().out
    assert "export OPENAI_BASE_URL=http://127.0.0.1:8471/v1" in printed and "export ANTHROPIC_MODEL=chat" in printed
    for alias in ("FABLE", "OPUS", "SONNET", "HAIKU"):  # the models Claude Code's agents ask for by these names
        assert f"export ANTHROPIC_DEFAULT_{alias}_MODEL=chat" in printed
    assert 'base_url = "http://127.0.0.1:8471/v1"' in printed and 'wire_api = "responses"' in printed
    opencode = json.loads(textwrap.dedent(printed.split("opencode.json:\n")[1].split("\n\n")[0]))
    assert opencode["providers"]["gramscii-network"]["models"]["chat"]["limit"]["context"] == 32768
    pi = json.loads(textwrap.dedent(printed.split("its\nprompt:\n")[1]))["providers"]["gramscii-network"]
    assert pi["compat"]["promptCacheKeyMode"] == "enabled" and pi["models"] == [{"id": "chat", "contextWindow": 32768}]
    run(monkeypatch, "connect", "--model", "coder")
    printed = capsys.readouterr().out
    assert "export ANTHROPIC_MODEL=coder" in printed and '"contextWindow": 65536' in printed
    with pytest.raises(SystemExit, match="no model 'other'"):
        run(monkeypatch, "connect", "--model", "other")


def test_status_without_the_agent_keeps_only_the_models_whose_options_this_llama_server_knows(
    tmp_path, monkeypatch, capsys
):
    home = tmp_path / "home"
    monkeypatch.setenv("GRAMSCII_NETWORK_HOME", str(home))
    run(monkeypatch, "create", "casa")
    binary = tmp_path / "llama-server"
    binary.write_text(STAND_IN)
    binary.chmod(0o755)
    settings = home / "settings.toml"
    settings.write_text(settings.read_text().replace('"llama-server"', json.dumps(str(binary))))
    moment = datetime.datetime.now(datetime.UTC).strftime(catalogue.MOMENT)
    url = f"{catalogue.HUB}/example/chat-GGUF/resolve/{'0' * 40}/chat-Q4_K_M.gguf"
    chat = catalogue.Model("chat", url, "0" * 64, 1 << 20, 2048, 0, ("--spec-type", "ngram-mod"), moment)
    coder = catalogue.Model(
        "coder", url.replace("chat", "coder"), "1" * 64, 1 << 20, 2048, 0, ("--spec-ngram-mod-n-max", "64"), moment
    )
    catalogue.save(home, catalogue.Catalogue(()).put(chat).put(coder))
    monkeypatch.setattr(cli.network, "gateway", lambda root, path, sent=None: None)  # the agent does not run
    capsys.readouterr()
    run(monkeypatch, "status")
    printed = capsys.readouterr().out
    assert "On its own it would keep: chat\n" in printed
    assert "Its llama-server does not know the options of: coder\n" in printed and "no room" not in printed
    settings.write_text(settings.read_text().replace(json.dumps(str(binary)), json.dumps(str(tmp_path / "none"))))
    with pytest.raises(SystemExit, match="llama-server does not run as"):
        run(monkeypatch, "status")
