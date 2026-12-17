"""The commands as the owner types them."""

import asyncio
import datetime
import importlib
import json
import plistlib
import sys
import textwrap

import pytest
from conftest import STAND_IN

from gramscii_network import catalogue, cli, hardware, hub, identity, manifest, phones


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
    root = tmp_path / "home"
    me = identity.load(root)
    certificate = identity.browser_certificate(me, ["100.101.102.103", "192.168.1.5", "192.168.1.6"])
    with pytest.raises(SystemExit, match="Start this computer first"):
        run(monkeypatch, "phone")
    (root / "browser.pem").write_text(certificate)
    monkeypatch.setattr(phones, "addresses", lambda subnets: ["100.101.102.103", "192.168.1.7"])
    with pytest.raises(SystemExit, match="No certified private address"):
        run(monkeypatch, "phone")
    monkeypatch.setattr(phones, "addresses", lambda subnets: ["100.101.102.103", "192.168.1.7", "192.168.1.5"])
    run(monkeypatch, "phone")
    printed = capsys.readouterr().out
    assert phones.fingerprint(root) in printed
    assert "192.168.1.6" not in printed and "192.168.1.7" not in printed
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


def test_a_setting_that_cannot_be_read_stops_the_command_and_names_it(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("GRAMSCII_NETWORK_HOME", str(home))
    run(monkeypatch, "create", "casa")
    settings = (home / "settings.toml").read_text()
    for wrong, said in (
        ("peer_port = 8470", 'peer_port = "door"'),
        ("idle_minutes = 5", "idle_minutes = -1"),
        ('lend = "when-free"', 'lend = "sometimes"'),
        ('lend = "when-free"', "lend = when"),
    ):
        (home / "settings.toml").write_text(settings.replace(*((wrong, said))))
        with pytest.raises(SystemExit):
            identity.settings(home)
    (home / "settings.toml").write_text(settings + 'subnets = ["192.168.1.0/24"]\n')
    read = identity.settings(home)
    assert (read.idle, read.answer) == (300, 600)
    assert identity.within("192.168.1.9", read.subnets) and not identity.within("100.64.0.1", read.subnets)
    assert read.asks("anyone", "Any Mac")  # no ask_only: every device
    (home / "settings.toml").write_text(settings + 'ask_only = ["Mac Studio", "0aa3c157c747"]\n')
    read = identity.settings(home)
    assert read.asks("x", "Mac Studio") and read.asks("0aa3c157c747", "?") and not read.asks("y", "Laptop")
    (home / "settings.toml").write_text(settings + 'ask_only = "Mac Studio"\n')
    with pytest.raises(SystemExit, match="ask_only"):
        identity.settings(home)


def test_a_guest_neither_invites_nor_revokes_and_each_side_is_told_what_joining_gives(tmp_path, monkeypatch, capsys):
    first = manifest.create(tmp_path / "a", "casa", False, "Mac A")
    key, public = identity.device_key()
    bundle = manifest.welcome(first, {"key": public, "name": "Laptop", "kind": "computer"}, None, guest=True)
    identity.join(tmp_path / "g", bundle, key)
    monkeypatch.setenv("GRAMSCII_NETWORK_HOME", str(tmp_path / "g"))
    for command in (("invite",), ("revoke", "Mac A", "--yes"), ("remove", "chat")):
        with pytest.raises(SystemExit, match="guest of the network, without its key"):
            run(monkeypatch, *command)
    server = manifest.create(tmp_path / "s", "office", True, "Server")
    monkeypatch.setenv("GRAMSCII_NETWORK_HOME", str(server.root))
    with pytest.raises(SystemExit, match="every computer joins as a guest"):
        run(monkeypatch, "invite", "--guest")


def test_a_member_is_told_where_the_server_is_now(tmp_path, monkeypatch, capsys):
    server_root, member_root = tmp_path / "server", tmp_path / "member"
    server = manifest.create(server_root, "office", True, "Server")
    key, public = identity.device_key()
    bundle = manifest.welcome(
        server,
        {"key": public, "name": "Mac", "kind": "computer"},
        {
            "device": server.device,
            "addresses": ["192.168.1.2"],
            "port": 8470,
        },
    )
    identity.join(member_root, bundle, key)
    monkeypatch.setenv("GRAMSCII_NETWORK_HOME", str(member_root))
    run(monkeypatch, "server", "server.office.lan", "10.0.0.2", "--port", "9470")
    assert identity.load(member_root).server == {
        "device": server.device,
        "addresses": ["server.office.lan", "10.0.0.2"],
        "port": 9470,
    }
    monkeypatch.setenv("GRAMSCII_NETWORK_HOME", str(server_root))
    with pytest.raises(SystemExit, match="Only a member"):
        run(monkeypatch, "server", "10.0.0.2")


def test_service_install_writes_a_service_that_starts_again_and_finds_llama_server(tmp_path, monkeypatch, capsys):
    home = tmp_path / "home"
    monkeypatch.setenv("GRAMSCII_NETWORK_HOME", str(home))
    run(monkeypatch, "create", "casa")
    service = importlib.import_module("gramscii_network.cli.service")  # cli.service is the command
    monkeypatch.setattr(service.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(service, "program", lambda: "/opt/bin/gramscii-network")
    ran = []
    monkeypatch.setattr(service, "_run", lambda *command, check=True: ran.append(command))
    for system in ("Darwin", "Linux"):
        monkeypatch.setattr(service.platform, "system", lambda system=system: system)
        run(monkeypatch, "service", "install")
    plist = plistlib.loads((tmp_path / "Library/LaunchAgents/com.gramscii.network.plist").read_bytes())
    assert plist["ProgramArguments"] == ["/opt/bin/gramscii-network", "start", "--log"] and plist["KeepAlive"]
    assert plist["EnvironmentVariables"]["GRAMSCII_NETWORK_HOME"] == str(home)
    unit = (tmp_path / ".config/systemd/user/gramscii-network.service").read_text()
    assert "ExecStart=/opt/bin/gramscii-network start --log" in unit and "Restart=on-failure" in unit
    assert any(command[:2] == ("launchctl", "bootstrap") for command in ran)
    assert ran[-3:] == [
        ("systemctl", "--user", "daemon-reload"),
        ("systemctl", "--user", "enable", "gramscii-network.service"),
        ("systemctl", "--user", "restart", "gramscii-network.service"),
    ]
    run(monkeypatch, "service", "remove")
    assert not (tmp_path / ".config/systemd/user/gramscii-network.service").exists()


async def test_add_gives_slots_and_refuses_a_context_beyond_what_the_model_was_trained_for(
    tmp_path, monkeypatch, fake_hub, capsys
):
    monkeypatch.setenv("GRAMSCII_NETWORK_HOME", str(tmp_path / "home"))
    run(monkeypatch, "create", "casa")

    async def header(session, url):
        return 128, 4096  # a model trained for 4,096 tokens

    monkeypatch.setattr(hub, "_header", header)
    repo = ["add", "example/tiny-GGUF", "--file", "tiny-Q4_K_M.gguf"]
    with pytest.raises(SystemExit, match="trained for 4,096 tokens"):
        await asyncio.to_thread(run, monkeypatch, *repo, "--context", "8192")
    await asyncio.to_thread(run, monkeypatch, *repo, "--slots", "2")
    model = catalogue.load(tmp_path / "home").get("tiny-q4_k_m")
    assert (model.context, model.slots, model.flags) == (4096, 2, ("-np", "2"))  # the default, cut to what it knows
    assert "2 requests at once, 4,096 tokens of context each" in capsys.readouterr().out


def test_connect_warns_when_a_model_s_context_is_too_small_for_coding_agents(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GRAMSCII_NETWORK_HOME", str(tmp_path / "home"))
    run(monkeypatch, "create", "casa")
    moment = datetime.datetime.now(datetime.UTC).strftime(catalogue.MOMENT)
    url = f"{catalogue.HUB}/example/chat-GGUF/resolve/{'0' * 40}/chat-Q4_K_M.gguf"
    catalogue.save(
        tmp_path / "home", catalogue.Catalogue((catalogue.Model("chat", url, "0" * 64, 1, 8192, 0, (), moment),))
    )
    monkeypatch.setattr(cli.agents, "gateway", lambda root, path, sent=None: None)
    run(monkeypatch, "connect")
    assert "coding agents send more" in capsys.readouterr().out
