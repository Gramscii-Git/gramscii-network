"""Two devices on loopback, with a stand-in for llama-server: the real agents, TLS, routing and process handling."""

import socket
import ssl
import sys
import textwrap

import pytest
from aiohttp import ClientConnectorError, ClientOSError, ClientSession, ServerDisconnectedError
from aiohttp.test_utils import TestServer

from gramscii_rete import identity
from gramscii_rete.agent import Agent
from gramscii_rete.backend import Files, Servers
from gramscii_rete.catalogue import load
from gramscii_rete.discovery import Seen
from gramscii_rete.hardware import GIB, Hardware

CATALOGUE = load()
EMBEDDER = CATALOGUE.get("embeddinggemma-300m")

STAND_IN = textwrap.dedent(f"""\
    #!{sys.executable}
    import json, os, sys
    from http.server import BaseHTTPRequestHandler, HTTPServer
    arguments = sys.argv[1:]
    weights = os.path.basename(arguments[arguments.index("-m") + 1])
    port = int(arguments[arguments.index("--port") + 1])
    class Answer(BaseHTTPRequestHandler):
        def _send(self, body):
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        def do_GET(self):
            self._send({{"status": "ok"}})
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self._send({{"weights": weights, "path": self.path, "input": request["input"]}})
        def log_message(self, *args):
            pass
    HTTPServer(("127.0.0.1", port), Answer).serve_forever()
""")


def _port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _hold(files: Files, model) -> None:
    """A sparse file of the model's size, marked as verified: the stand-in never reads it."""
    with files.path(model).open("wb") as out:
        out.truncate(model.bytes)
    files.path(model).with_name(model.file + ".sha256").write_text(model.sha256 + "\n")


class Device:
    def __init__(self, root, me, name, lend="always"):
        self.me = me
        binary = root / "llama-server"
        binary.write_text(STAND_IN)
        binary.chmod(0o755)
        settings = identity.Settings(lend, False, None, _port(), _port(), str(binary))
        self.files = Files(root / "models")
        machine = Hardware(name, 16 * GIB, "metal", 16 * GIB * 2 // 3, 100 * GIB)
        self.servers = Servers(self.files, 10 * GIB, str(binary), root / "logs")
        self.agent = Agent(me, settings, CATALOGUE, machine, self.files, self.servers)

    async def start(self):
        self.agent.session = ClientSession()
        self.gateway = TestServer(self.agent.gateway_app(), host="127.0.0.1")
        await self.gateway.start_server()
        self.door = TestServer(self.agent.peer_app(), host="127.0.0.1")
        await self.door.start_server(ssl=self.me.context(server=True))

    async def close(self):
        await self.servers.close()
        await self.gateway.close()
        await self.door.close()
        await self.agent.session.close()


@pytest.fixture
async def pair(tmp_path):
    first = identity.create(tmp_path / "a", "home")
    second = identity.join(tmp_path / "b", first.bundle())
    a, b = Device(tmp_path / "a", first, "Mac A"), Device(tmp_path / "b", second, "Mac B")
    await a.start()
    await b.start()
    a.agent.seen(second.device, Seen(second.device, ("127.0.0.1",), b.door.port))
    yield a, b
    await a.close()
    await b.close()


async def _ask(device: Device, model: str):
    async with ClientSession() as session:
        async with session.post(
            f"http://127.0.0.1:{device.gateway.port}/v1/embeddings", json={"model": model, "input": "ciao"}
        ) as response:
            return response.status, response.headers.get("X-Gramscii-Rete-Device"), await response.json()


async def test_a_device_without_the_model_gets_the_answer_from_the_one_that_holds_it(pair):
    a, b = pair
    _hold(b.files, EMBEDDER)
    await a.agent._read(a.agent.peers[b.me.device])
    status, device, body = await _ask(a, EMBEDDER.name)
    assert (status, device) == (200, "Mac B")
    assert body == {"weights": EMBEDDER.file, "path": "/v1/embeddings", "input": "ciao"}
    assert list(b.servers.running) == [EMBEDDER.name] and b.servers.active == 0


async def test_a_device_with_the_model_answers_itself(pair):
    a, b = pair
    _hold(a.files, EMBEDDER)
    _hold(b.files, EMBEDDER)
    await a.agent._read(a.agent.peers[b.me.device])
    assert (await _ask(a, EMBEDDER.name))[:2] == (200, "Mac A")


async def test_a_device_that_does_not_lend_is_not_asked(tmp_path):
    first = identity.create(tmp_path / "a", "home")
    second = identity.join(tmp_path / "b", first.bundle())
    a, b = Device(tmp_path / "a", first, "Mac A"), Device(tmp_path / "b", second, "Mac B", lend="never")
    await a.start()
    await b.start()
    try:
        a.agent.seen(second.device, Seen(second.device, ("127.0.0.1",), b.door.port))
        _hold(b.files, EMBEDDER)
        await a.agent._read(a.agent.peers[second.device])
        status, _, body = await _ask(a, EMBEDDER.name)
        assert status == 503 and "no free device" in body["error"]["message"]
        assert b.servers.running == {}
    finally:
        await a.close()
        await b.close()


async def test_a_model_outside_the_catalogue_is_refused(pair):
    a, _ = pair
    status, _, body = await _ask(a, "somebody-elses-model")
    assert status == 404 and body["error"]["type"] == "model_not_found"


async def test_both_devices_plan_the_same(pair):
    a, b = pair
    b.agent.seen(a.me.device, Seen(a.me.device, ("127.0.0.1",), a.door.port))
    await a.agent._read(a.agent.peers[b.me.device])
    await b.agent._read(b.agent.peers[a.me.device])
    a.agent.replan()
    b.agent.replan()
    assert a.agent.plan == b.agent.plan
    assert set(a.agent.plan.holds) == {a.me.device, b.me.device}


async def test_a_device_of_another_network_cannot_read_or_ask(pair, tmp_path):
    _, b = pair
    stranger = identity.create(tmp_path / "c", "neighbour")
    async with ClientSession() as session:
        with pytest.raises(ClientConnectorError):
            await session.get(
                f"https://127.0.0.1:{b.door.port}/state",
                ssl=stranger.context(server=False),
                server_hostname=identity.hostname(b.me.device),
            )


async def test_a_device_is_checked_against_the_id_it_announced(pair):
    a, b = pair
    async with ClientSession() as session:
        with pytest.raises(ClientConnectorError) as raised:
            await session.get(
                f"https://127.0.0.1:{b.door.port}/state",
                ssl=a.me.context(server=False),
                server_hostname=identity.hostname("someone-else"),
            )
    assert isinstance(raised.value.os_error, ssl.SSLCertVerificationError)


async def test_the_door_refuses_a_client_without_the_network_certificate(pair, tmp_path):
    _, b = pair
    stranger = identity.create(tmp_path / "c", "neighbour")
    # Clients that skip every check of their own, one with no certificate and one with another network's:
    # only the door's own check can stop them.
    for chain in (None, stranger):
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
        if chain is not None:
            context.load_cert_chain(chain.root / "device.pem", chain.root / "device.key")
        async with ClientSession() as session:
            with pytest.raises((ClientConnectorError, ClientOSError, ServerDisconnectedError)):
                async with session.get(f"https://127.0.0.1:{b.door.port}/state", ssl=context) as response:
                    await response.read()
