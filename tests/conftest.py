"""What the tests share: a stand-in for Hugging Face serving tiny model files, a stand-in for llama-server, and
devices built from the real agent on loopback."""

import datetime
import hashlib
import socket
import sys
import textwrap
from contextlib import contextmanager

import pytest
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer

from gramscii_network import catalogue, hardware, hub, identity, manifest
from gramscii_network.agent import Agent
from gramscii_network.backend import Files, Servers
from gramscii_network.hardware import GIB, Hardware

REVISION = "0123456789abcdef0123456789abcdef01234567"
WEIGHTS = {"tiny-Q4_K_M.gguf": b"tiny weights " * 300, "small-Q8_0.gguf": b"small weights " * 900}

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


@pytest.fixture
async def fake_hub(monkeypatch):
    """Hugging Face with one repository, example/tiny-GGUF, holding WEIGHTS; counts the file downloads."""
    downloads = []

    async def info(request):
        if request.match_info["repo"] != "example/tiny-GGUF":
            return web.json_response({"error": "not found"}, status=404)
        return web.json_response({"sha": REVISION, "gated": False})

    async def tree(request):
        files = [
            {"path": name, "lfs": {"oid": hashlib.sha256(data).hexdigest(), "size": len(data)}}
            for name, data in WEIGHTS.items()
        ]
        return web.json_response([*files, {"path": "README.md", "size": 10}])

    async def resolve(request):
        name, data = request.match_info["file"], WEIGHTS[request.match_info["file"]]
        if request.http_range.start:  # the rest of a file, after an interrupted download
            downloads.append(f"{name} from {request.http_range.start}")
            headers = {"Content-Range": f"bytes {request.http_range.start}-{len(data) - 1}/{len(data)}"}
            return web.Response(body=data[request.http_range], status=206, headers=headers)
        downloads.append(name)
        return web.Response(body=data)

    app = web.Application()
    app.router.add_get("/api/models/{repo:[^/]+/[^/]+}", info)
    app.router.add_get("/api/models/{repo:[^/]+/[^/]+}/tree/{revision}", tree)
    app.router.add_get("/{owner}/{name}/resolve/{revision}/{file}", resolve)
    server = TestServer(app, host="127.0.0.1")
    await server.start_server()
    monkeypatch.setattr(catalogue, "HUB", f"http://127.0.0.1:{server.port}")
    yield downloads
    await server.close()


async def tiny_model(name: str, file: str) -> catalogue.Model:
    async with ClientSession() as session:
        return await hub.resolve(session, "example/tiny-GGUF", file, name, 2048, ())


@pytest.fixture(autouse=True)
def roomy_disk(monkeypatch):
    """Every device of the tests has 100 GiB free, whatever the disk running them has, less the model files written."""

    def free(path):
        return 100 * GIB - sum(
            file.stat().st_size for file in path.glob("*.gguf*") if file.suffix in (".gguf", ".part")
        )

    monkeypatch.setattr(hardware, "disk_free", free)


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class Node:
    """One device: the real agent, its doors on loopback, and the stand-in llama-server."""

    def __init__(self, me: identity.Identity, name: str, lend: str = "always", download: bool = False):
        self.me = me
        binary = me.root / "llama-server"
        binary.write_text(STAND_IN)
        binary.chmod(0o755)
        self.settings = identity.Settings(
            lend, download, None, free_port(), free_port(), str(binary), free_port(), free_port()
        )
        self.files = Files(me.root / "models")
        machine = Hardware(name, 16 * GIB, "metal", 16 * GIB * 2 // 3)
        self.servers = Servers(self.files, 10 * GIB, str(binary), me.root / "logs")
        self.agent = Agent(me, self.settings, machine, self.files, self.servers)

    @property
    def port(self) -> int:
        """The peer door's port."""
        return self.settings.peer_port

    async def start(self):
        self.agent.session = ClientSession()
        self.gateway = TestServer(self.agent.serving.app(), host="127.0.0.1")
        await self.gateway.start_server()
        await self.agent.door.open("127.0.0.1", self.port)
        if self.me.invites:
            await self.agent.phones.open("127.0.0.1", self.settings.phone_port, self.settings.certificate_port)
        return self

    async def close(self):
        await self.agent.close()
        await self.servers.close()
        await self.gateway.close()
        await self.agent.session.close()

    async def ask(self, model: str):
        async with ClientSession() as session:
            async with session.post(
                f"http://127.0.0.1:{self.gateway.port}/v1/embeddings", json={"model": model, "input": "ciao"}
            ) as response:
                return response.status, response.headers.get("X-Gramscii-Network-Device"), await response.json()


@contextmanager
def signed_long_ago(monkeypatch):
    """Certificates signed two hours ago, as a network made before manifests (gramscii-network 0.1) holds them."""
    with monkeypatch.context() as patch:
        patch.setattr(identity, "BACKDATE", datetime.timedelta(hours=2))
        yield


def joined_before_manifests(root, first: identity.Identity, server: dict | None) -> identity.Identity:
    """A device paired the way gramscii-network 0.1 paired it: a certificate, and no manifest."""
    key, public = identity.device_key()
    return identity.join(root, first.bundle(public, server, "computer"), key)


def created(root, network: str, server: bool = False) -> identity.Identity:
    """A new network, its first device declared in the manifest, as `gramscii-network create` makes it."""
    return manifest.create(root, network, server, "Mac")


def paired(
    root, first: identity.Identity, server: dict | None, name: str = "Mac", kind: str = "computer"
) -> identity.Identity:
    """A device joined to `first`'s network the way pairing joins it, declared in the manifest."""
    key, public = identity.device_key()
    bundle = manifest.welcome(first, {"key": public, "name": name, "kind": kind}, server)
    me = identity.join(root, bundle, key)
    manifest.receive(root, bundle["manifest"])
    return me
