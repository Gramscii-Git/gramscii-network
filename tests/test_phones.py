"""Phones: a phone, played here by Python with the phone's own protocol, pairs through the phone door of a real agent
and uses the network through it."""

import asyncio
import base64
import datetime
import ipaddress
import json
import secrets
import ssl
import string
import struct
import time
from dataclasses import replace

import pytest
from aiohttp import ClientSession
from aiohttp.test_utils import TestServer
from conftest import Node, created, paired, tiny_model
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

from gramscii_network import catalogue, identity, manifest, pairing, peers, phones


class Phone:
    """What the web app does, with the same keys and the same requests."""

    def __init__(self, node: Node):
        self.node = node
        self.key, self.public = identity.device_key()
        self.base = f"https://127.0.0.1:{node.settings.phone_port}"
        self.trust = ssl.create_default_context(cafile=node.me.root / "phones.pem")  # the certificate it installed
        self.device: str | None = None
        self.token: str | None = None

    async def pair(self, name: str = "Telefono di Anna") -> dict:
        async def confirm(digits, request):
            return True

        invitation = pairing.Invitation(lambda request: manifest.welcome(self.node.me, request, None), confirm)
        server = TestServer(invitation.app(), host="127.0.0.1")
        await server.start_server()
        identity.store(self.node.me.root / phones.INVITATION, json.dumps({"port": server.port}).encode(), False)
        try:
            request = {"key": self.public, "name": name, "kind": "phone"}
            bundle = await pairing.join(f"{self.base}/pair", request, lambda digits: None, ssl=self.trust)
        finally:
            (self.node.me.root / phones.INVITATION).unlink()
            await server.close()
        self.device = bundle["device"]
        return bundle

    async def call(self, method: str, path: str, **options):
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        async with ClientSession() as session:
            async with session.request(
                method, f"{self.base}{path}", ssl=self.trust, headers=headers, **options
            ) as response:
                json_answer = response.content_type == "application/json"
                return response.status, await response.json() if json_answer else await response.text()

    def sign(self, challenge: str) -> str:
        return base64.b64encode(self.key.sign(base64.b64decode(challenge), ec.ECDSA(hashes.SHA256()))).decode()

    async def sign_in(self) -> int:
        _, answer = await self.call("GET", "/phone/challenge")
        signed = {"device": self.device, "challenge": answer["challenge"], "signature": self.sign(answer["challenge"])}
        status, answer = await self.call("POST", "/phone/session", json=signed)
        self.token = answer.get("token")
        return status


@pytest.fixture
async def home(tmp_path, fake_hub):
    tiny = await tiny_model("tiny", "tiny-Q4_K_M.gguf")
    me = created(tmp_path / "a", "home")
    catalogue.save(me.root, catalogue.Catalogue(()).put(tiny))
    node = await Node(me, "Mac A").start()
    yield node, tiny
    await node.close()


async def test_a_phone_pairs_through_the_phone_door_and_never_receives_the_network_key(home):
    node, _ = home
    phone = Phone(node)
    bundle = await phone.pair()
    assert bundle["key"] is None and bundle["server"] is None
    entry = manifest.load(node.me.root).get(phone.device)
    assert (entry.name, entry.kind, entry.revoked) == ("Telefono di Anna", "phone", None)


async def test_without_an_open_invitation_the_phone_door_says_so(home):
    node, _ = home
    status, answer = await Phone(node).call("POST", "/pair/commit", json={"commitment": "x"})
    assert (status, answer["error"]["type"]) == (409, "closed")


async def test_a_phone_proves_itself_by_signing_a_challenge_with_its_declared_key(home):
    node, _ = home
    phone = Phone(node)
    await phone.pair()
    assert (await phone.call("GET", "/phone/network"))[0] == 401
    assert await phone.sign_in() == 200
    status, network = await phone.call("GET", "/phone/network")
    assert status == 200 and network["network"] == "home" and network["devices"][0]["name"] == "Mac A"
    # A challenge answers once, a signature by another key answers never, and a computer opens no phone session.
    _, answer = await phone.call("GET", "/phone/challenge")
    signed = {"device": phone.device, "challenge": answer["challenge"], "signature": phone.sign(answer["challenge"])}
    assert (await phone.call("POST", "/phone/session", json=signed))[0] == 200
    assert (await phone.call("POST", "/phone/session", json=signed))[0] == 403
    letters = string.ascii_uppercase + string.ascii_lowercase + string.digits + "+/"
    last = answer["challenge"].rstrip("=")[-1]  # it carries two bits the bytes do not use
    spelled = answer["challenge"].replace(last + "=", letters[letters.index(last) ^ 1] + "=")
    assert spelled != answer["challenge"] and base64.b64decode(spelled) == base64.b64decode(answer["challenge"])
    resent = {**signed, "challenge": spelled}
    assert (await phone.call("POST", "/phone/session", json=resent))[0] == 403
    impostor = Phone(node)
    impostor.device = phone.device
    assert await impostor.sign_in() == 403
    computer = Phone(node)
    computer.device = node.me.device
    computer.key = serialization.load_pem_private_key((node.me.root / "device.key").read_bytes(), password=None)
    assert await computer.sign_in() == 403


async def test_a_revoked_phone_loses_its_session_and_opens_no_other(home):
    node, _ = home
    phone = Phone(node)
    await phone.pair()
    assert await phone.sign_in() == 200
    manifest.revoke(node.me, phone.device)
    node.agent.reread_manifest()
    assert (await phone.call("GET", "/phone/network"))[0] == 401
    assert await phone.sign_in() == 403


async def test_a_phone_asks_the_network_s_models_and_reports_what_it_could_hold(home):
    node, tiny = home
    await node.agent.keeper.download(tiny)
    phone = Phone(node)
    await phone.pair()
    await phone.sign_in()
    status, models = await phone.call("GET", "/phone/v1/models")
    assert status == 200 and [model["id"] for model in models["data"]] == ["tiny"]
    status, answer = await phone.call("POST", "/phone/v1/embeddings", json={"model": "tiny", "input": "ciao"})
    assert (status, answer["input"]) == (200, "ciao")
    report = {"version": "0.3.0", "storage": 64 << 30, "memory": 8, "wasm_memory": 2 << 30, "gpu": "apple"}
    assert (await phone.call("POST", "/phone/report", json=report))[0] == 200
    assert (await phone.call("POST", "/phone/report", json={"storage": "a lot"}))[0] == 400
    _, network = await phone.call("GET", "/phone/network")
    assert network["phones"] == [{"device": phone.device, "name": "Telefono di Anna", "kind": "phone", **report}]


async def test_the_phone_door_certificate_names_this_computer_and_lasts_what_phones_accept(home):
    node, _ = home
    certificate = x509.load_pem_x509_certificate((node.me.root / "browser.pem").read_bytes())
    authority = x509.load_pem_x509_certificate((node.me.root / "phones.pem").read_bytes())
    certificate.verify_directly_issued_by(authority)
    network = x509.load_pem_x509_certificate((node.me.root / "network.pem").read_bytes())
    assert authority.public_key().public_numbers() != network.public_key().public_numbers()
    names = certificate.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    assert ipaddress.ip_address("127.0.0.1") in names.get_values_for_type(x509.IPAddress)
    usage = certificate.extensions.get_extension_for_class(x509.ExtendedKeyUsage).value
    assert list(usage) == [x509.oid.ExtendedKeyUsageOID.SERVER_AUTH]
    lasts = certificate.not_valid_after_utc - certificate.not_valid_before_utc
    assert lasts <= datetime.timedelta(days=398)


async def test_the_certificate_phones_install_cannot_vouch_for_a_site_on_the_internet(home, tmp_path):
    node, _ = home
    authority, key = identity.phone_authority(node.me)
    server_key = ec.generate_private_key(ec.SECP256R1())
    now = datetime.datetime.now(datetime.UTC)
    forged = (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "bank.example")]))
        .issuer_name(authority.subject)
        .public_key(server_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=30))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName("bank.example")]), critical=False)
        .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(key.public_key()), critical=False)
        .sign(key, hashes.SHA256())
    )
    (tmp_path / "forged.pem").write_text(identity.pem(forged))
    (tmp_path / "forged.key").write_bytes(identity.key_pem(server_key))
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(tmp_path / "forged.pem", tmp_path / "forged.key")
    server = await asyncio.start_server(lambda reader, writer: writer.close(), "127.0.0.1", 0, ssl=context)
    port = server.sockets[0].getsockname()[1]
    phone_trust = ssl.create_default_context(cafile=node.me.root / "phones.pem")
    try:
        with pytest.raises(ssl.SSLCertVerificationError, match="name constraint|permitted subtree"):
            await asyncio.open_connection("127.0.0.1", port, ssl=phone_trust, server_hostname="bank.example")
    finally:
        server.close()


async def test_a_phone_is_refused_at_the_door_between_computers(home, tmp_path, caplog):
    node, _ = home
    phone = Phone(node)
    bundle = await phone.pair()
    (tmp_path / "phone.pem").write_text(bundle["device_certificate"])
    (tmp_path / "phone.key").write_bytes(identity.key_pem(phone.key))
    client = ssl.create_default_context(cafile=node.me.root / "network.pem")
    client.load_cert_chain(tmp_path / "phone.pem", tmp_path / "phone.key")
    door = f"https://127.0.0.1:{node.port}"
    async with ClientSession() as session:
        for method, path in (("GET", "/state"), ("POST", "/rekey"), ("POST", "/v1/embeddings")):
            options = {"ssl": client, "server_hostname": identity.hostname(node.me.device), "json": {}}
            async with session.request(method, door + path, **options) as response:
                assert response.status == 403, path
    assert caplog.text.count("tried the door between computers") == 1


async def test_a_new_network_key_not_endorsed_by_the_current_one_is_refused(tmp_path):
    first = created(tmp_path / "a", "home")
    second = paired(tmp_path / "b", first, None)
    package = manifest.rekeyed(first, set())[second.device]
    stranger = ec.generate_private_key(ec.SECP256R1())
    forged = stranger.sign(package["network"].encode(), ec.ECDSA(hashes.SHA256()))
    with pytest.raises(ValueError, match="not endorsed"):
        manifest.install(second, package | {"endorsement": base64.b64encode(forged).decode()})
    assert manifest.install(second, package).admits(second.device)


async def test_the_certificate_page_hands_out_the_certificate_for_phones_and_its_fingerprint(home):
    node, _ = home
    base = f"http://127.0.0.1:{node.settings.certificate_port}"
    async with ClientSession() as session:
        async with session.get(f"{base}/") as response:
            page = await response.text()
        async with session.get(f"{base}/gramscii-network.crt") as response:
            der = await response.read()
            kind = response.headers["Content-Type"]
    assert phones.fingerprint(node.me.root) in page
    assert kind == "application/x-x509-ca-cert"
    assert der == x509.load_pem_x509_certificate((node.me.root / "phones.pem").read_bytes()).public_bytes(
        serialization.Encoding.DER
    )


async def test_a_phone_stays_when_the_network_gets_a_new_key_though_it_cannot_answer(tmp_path):
    first = created(tmp_path / "a", "home")
    away = paired(tmp_path / "b", first, None)
    phone = paired(tmp_path / "p", first, None, name="Telefono", kind="phone")
    gone = paired(tmp_path / "c", first, None)
    assert not (tmp_path / "p" / "network.key").exists()
    assert phone.device not in manifest.rekeyed(first, set())  # no package, so never the network's key
    async with ClientSession() as session:
        assert await peers.rekey(first, session, {gone.device}, [], {}) == ([], [])
    held = manifest.load(first.root)
    assert held.admits(phone.device) and not held.admits(gone.device) and not held.admits(away.device)


async def test_after_a_new_network_key_a_phone_signs_in_without_installing_anything(home):
    node, _ = home
    phone = Phone(node)
    await phone.pair()
    async with ClientSession() as session:
        await peers.rekey(node.me, session, set(), [], {})
    await node.agent.rekeyed()
    assert await phone.sign_in() == 200


async def test_a_phone_reaches_the_phone_door_of_a_computer_with_a_vpn_and_a_public_address(home, monkeypatch):
    node, _ = home
    monkeypatch.setattr(phones, "addresses", lambda subnets=(): ["100.101.102.103", "192.168.1.5", "203.0.113.7"])
    await node.agent.phones.open("127.0.0.1", node.settings.phone_port, node.settings.certificate_port)
    status, answer = await Phone(node).call("GET", "/phone/challenge")
    assert status == 200 and answer["challenge"]
    certificate = x509.load_pem_x509_certificate((node.me.root / "browser.pem").read_bytes())
    names = certificate.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    assert sorted(map(str, names.get_values_for_type(x509.IPAddress))) == ["127.0.0.1", "192.168.1.5"]


async def test_a_phone_s_request_is_the_network_s_so_a_computer_that_does_not_lend_passes_it_on(home):
    node, tiny = home
    await node.agent.keeper.download(tiny)
    phone = Phone(node)
    await phone.pair()
    await phone.sign_in()
    asked = {"model": "tiny", "input": "ciao"}
    node.agent.settings = replace(node.agent.settings, lend="never")
    assert (await phone.call("POST", "/phone/v1/embeddings", json=asked))[0] == 503  # no other device holds it
    assert not node.servers.running
    assert (await node.ask("tiny"))[0] == 200  # the computer's own apps it serves whatever it lends
    node.agent.settings = replace(node.agent.settings, lend="always")
    assert (await phone.call("POST", "/phone/v1/embeddings", json=asked))[0] == 200
    assert (await phone.call("POST", "/phone/v1/..%2Fslots%2F0%3Faction=erase", json=asked))[0] == 404


async def test_the_door_keeps_no_challenge_it_gives_and_takes_only_its_own_unexpired(home, monkeypatch):
    node, _ = home
    door = node.agent.phones
    phone = Phone(node)
    await phone.pair()

    def held() -> dict[str, int]:
        return {name: len(value) for name, value in vars(door).items() if isinstance(value, dict | list | set)}

    before = held()
    for _ in range(50):
        assert (await phone.call("GET", "/phone/challenge"))[0] == 200
    assert held() == before  # whoever asks, from wherever, fills nothing and pushes no phone out
    _, answer = await phone.call("GET", "/phone/challenge")
    raw = base64.b64decode(answer["challenge"])
    later = struct.pack(">d", time.monotonic() + 3600) + raw[8:]  # a deadline the phone pushed on
    for challenge in (base64.b64encode(later).decode(), base64.b64encode(secrets.token_bytes(56)).decode(), "?"):
        signed = {"device": phone.device, "challenge": challenge, "signature": phone.sign(challenge)}
        assert (await phone.call("POST", "/phone/session", json=signed))[0] == 403
    late = time.monotonic() + phones.CHALLENGE + 1
    monkeypatch.setattr(phones.time, "monotonic", lambda: late)
    signed = {"device": phone.device, "challenge": answer["challenge"], "signature": phone.sign(answer["challenge"])}
    assert (await phone.call("POST", "/phone/session", json=signed))[0] == 403


async def test_a_body_of_another_shape_at_the_phone_door_is_refused_without_failing(home, caplog):
    node, _ = home
    phone = Phone(node)
    async with ClientSession() as session:
        for body in (b"ciao", b"[]"):
            async with session.post(f"{phone.base}/phone/session", data=body, ssl=phone.trust) as response:
                assert response.status == 400
    assert "Traceback" not in caplog.text
    await phone.pair()
    await phone.sign_in()
    status, _ = await phone.call("POST", "/phone/report", data=b'{"memory": NaN}')
    assert status == 400  # a report the web app of every phone could not read


async def test_a_phone_holds_one_session_however_often_it_signs_in(home):
    node, _ = home
    phone = Phone(node)
    await phone.pair()
    await phone.sign_in()
    first = phone.token
    await phone.sign_in()
    assert len(node.agent.phones.sessions) == 1 and first not in node.agent.phones.sessions


async def test_the_web_app_runs_only_its_own_scripts(home, tmp_path, monkeypatch):
    node, _ = home
    app = tmp_path / "web"
    app.mkdir()
    (app / "index.html").write_text("<!DOCTYPE html>")
    monkeypatch.setattr(phones, "APP", app)
    async with ClientSession() as session:
        async with session.get(f"{Phone(node).base}/", ssl=Phone(node).trust) as response:
            policy = response.headers["Content-Security-Policy"]
    assert "script-src 'self' 'wasm-unsafe-eval'" in policy and "'unsafe-inline'" not in policy


async def test_setup_guide_links_to_the_receiving_interface_even_with_an_untrusted_host(home):
    node, _ = home
    url = f"http://127.0.0.1:{node.settings.certificate_port}"
    async with ClientSession() as session:
        async with session.get(url, headers={"Host": "example.org:9000"}) as response:
            page = await response.text()
            assert response.headers["Cache-Control"] == "no-store"
            assert "default-src 'none'" in response.headers["Content-Security-Policy"]
        async with session.get(f"{url}/phone_setup.css") as response:
            assert response.status == 200 and response.content_type == "text/css"
    assert "example.org" not in page
    assert f'href="https://127.0.0.1:{node.settings.phone_port}/"' in page
    assert "Certificate Trust Settings" in page and "CA certificate" in page


async def test_studio_phone_invite_starts_after_trust_and_only_admits_a_phone(home, monkeypatch):
    from gramscii_network.cli import network
    from gramscii_network.studio.workspace import Workspace

    node, _ = home
    root = node.me.root
    monkeypatch.setenv("GRAMSCII_NETWORK_HOME", str(root))
    (root / "settings.toml").write_text(
        f"gateway_port = {node.gateway.port}\nphone_port = {node.settings.phone_port}\n"
        f'certificate_port = {node.settings.certificate_port}\nsubnets = ["127.0.0.0/8"]\n'
    )
    events = asyncio.Queue()
    work = Workspace(root, events.put_nowait)
    await work.operate({"action": "phone"})
    assert events.get_nowait() == {"noPhoneAddress": True}
    assert not (root / phones.INVITATION).exists()

    async def open_invitation():
        phone = Phone(node)
        worker = asyncio.create_task(work.operate({"action": "phone"}))
        event = await events.get()
        assert event["fingerprint"] == phones.fingerprint(root)
        (link,) = event["phoneSetup"]
        assert link["app"] == phone.base + "/"
        assert link["setup"] == f"http://127.0.0.1:{node.settings.certificate_port}/"
        assert link["codes"]["setup"] != link["codes"]["app"]
        assert not (root / phones.INVITATION).exists()
        work.question.set_result(True)
        assert await events.get() == {"phoneReady": pairing.WINDOW}
        return worker, phone

    def interfaces(subnets):
        assert subnets == (ipaddress.ip_network("127.0.0.0/8"),)
        return ["127.0.0.1", "10.0.0.3", "203.0.113.1"]

    monkeypatch.setattr(phones, "addresses", interfaces)
    worker, phone = await open_invitation()
    with pytest.raises(SystemExit, match="already open"):
        await network.invite(dialog=work, phone_only=True)
    request = {"key": phone.public, "name": "Pocket", "kind": "computer"}
    with pytest.raises(SystemExit, match="refused"):
        await pairing.join(f"{phone.base}/pair", request, lambda digits: None, ssl=phone.trust)
    with pytest.raises(ValueError, match="declined"):
        await worker
    assert not (root / phones.INVITATION).exists()
    assert not any(entry.name == "Pocket" for entry in manifest.load(root).admitted)
    worker, phone = await open_invitation()
    request.update(kind="phone", key=phone.public)
    shown = []
    join = asyncio.create_task(pairing.join(f"{phone.base}/pair", request, shown.append, ssl=phone.trust))
    check = (await events.get())["confirm"]
    assert check["kind"] == "phone" and shown == [check["digits"]]
    work.question.set_result(True)
    bundle = await join
    await worker
    assert bundle["key"] is None and manifest.load(root).get(bundle["device"]).kind == "phone"
    assert not (root / phones.INVITATION).exists()


async def test_phone_reports_a_busy_invitation_without_consuming_another_code(home):
    node, _ = home
    phone = Phone(node)
    invitation = pairing.Invitation(None, None)
    async with TestServer(invitation.app(), host="127.0.0.1") as server:
        path = node.me.root / phones.INVITATION
        path.write_text(json.dumps({"port": server.port}))
        status, answer = await phone.call("POST", "/pair/reveal", json={})
        assert status == 409 and answer["error"]["type"] == "closed"
        commit = {"commitment": base64.b64encode(secrets.token_bytes(32)).decode()}
        assert (await phone.call("POST", "/pair/commit", json=commit))[0] == 200
        status, answer = await phone.call("POST", "/pair/commit", json=commit)
        assert status == 409 and answer["error"]["type"] == "in_use"
