"""What the tests share: a stand-in for Hugging Face serving tiny model files, a stand-in for llama-server, which
answers one request at a time unless its model names more slots, and devices built from the real agent on loopback."""

import hashlib
import socket
import struct
import sys
import textwrap
from pathlib import Path

import pytest
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer

from gramscii_network import catalogue, hardware, hub, identity, manifest, reports
from gramscii_network.agent import Agent
from gramscii_network.backend import Files, Servers
from gramscii_network.hardware import GIB, Hardware

REVISION = "0123456789abcdef0123456789abcdef01234567"


def gguf_file(pairs: dict, weights: bytes) -> bytes:
    """A GGUF file of version 3: a header of `pairs` (integers, strings and lists of either), then `weights`."""

    def string(text: str) -> bytes:
        return struct.pack("<Q", len(text.encode())) + text.encode()

    def value(item) -> bytes:
        if isinstance(item, str):
            return struct.pack("<I", 8) + string(item)
        if isinstance(item, list):
            kind = 8 if isinstance(item[0], str) else 4
            items = [string(x) if kind == 8 else struct.pack("<I", x) for x in item]
            return struct.pack("<IIQ", 9, kind, len(item)) + b"".join(items)
        return struct.pack("<II", 4, item)

    header = b"GGUF" + struct.pack("<IQQ", 3, 0, len(pairs))
    return header + b"".join(string(key) + value(item) for key, item in pairs.items()) + weights


def tiny_header(layers: int) -> dict:
    """A header with `layers` layers of 2 key-value heads 16 wide: 128 bytes of cache per token and layer."""
    return {
        "general.architecture": "llama",
        "llama.block_count": layers,
        "llama.embedding_length": 64,
        "llama.attention.head_count": 4,
        "llama.attention.head_count_kv": 2,
        "tokenizer.ggml.tokens": ["<s>", "</s>", "ciao"],
    }


WEIGHTS = {
    "tiny-Q4_K_M.gguf": gguf_file(tiny_header(2), b"tiny weights " * 300),
    "small-Q8_0.gguf": gguf_file(tiny_header(4), b"small weights " * 900),
}

# The help of the stand-in: options with a short name, aligned as llama-server aligns them, a list of values on the
# option's own line, an option it says was removed, and an option named only in a description.
HELP = [
    "-m,    --model FNAME   model path",
    "-a,    --alias STRING   set model name aliases, comma-separated (to be used by API)",
    "-c,    --ctx-size N   size of the prompt context",
    "-ngl,  --gpu-layers N   layers to store in VRAM",
    "--host HOST   ip address to listen",
    "--port PORT   port to listen",
    "-cram, --cache-ram N   maximum cache size in MiB",
    "-np,   --parallel N   server slots",
    "-kvu,  --kv-unified, -no-kvu, --no-kv-unified   use single unified KV buffer shared across all sequences",
    "-fa,   --flash-attn [on|off|auto]   set Flash Attention use",
    "--spec-type none,draft-simple,ngram-simple,ngram-mod",
    "                      types of speculative decoding, sized by --spec-ngram-mod-n-max for ngram-mod",
    "--draft-max N         the argument has been removed. use --spec-draft-n-max",
    "--spec-draft-model, -md, --model-draft FNAME   draft model for speculative decoding",
]

STAND_IN = textwrap.dedent(f"""\
    #!{sys.executable}
    import json, os, sys
    from http.server import BaseHTTPRequestHandler, HTTPServer
    HELP = {HELP!r}
    arguments = sys.argv[1:]
    if arguments == ["--version"]:
        sys.exit(print("version: 0 (stand-in)", file=sys.stderr))
    if arguments == ["--help"]:
        sys.exit(print(*HELP, sep="\\n"))
    weights = os.path.basename(arguments[arguments.index("-m") + 1])
    alias = arguments[arguments.index("--alias" if "--alias" in arguments else "-m") + 1]  # as llama-server names it
    named = "--spec-draft-model" in arguments
    draft = {{"draft": os.path.basename(arguments[arguments.index("--spec-draft-model") + 1])}} if named else {{}}
    port = int(arguments[arguments.index("--port") + 1])
    slots = int(arguments[arguments.index("-np") + 1]) if "-np" in arguments else 1
    class Answer(BaseHTTPRequestHandler):
        def _send(self, body):
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        def do_GET(self):
            self._send({{"total_slots": slots}} if self.path == "/props" else {{"status": "ok"}})
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if request.get("stream"):  # pieces of an answer; one that asks to die midway stops after the first
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                dies = "die midway" in json.dumps(request.get("messages"))
                half = b'data: {{"choices": [{{"delta": {{"content": "half"}}}}]}}\\n\\n'
                for piece in (half, b"data: [DONE]\\n\\n"):
                    self.wfile.write(b"%x\\r\\n%s\\r\\n" % (len(piece), piece))
                    self.wfile.flush()
                    if dies:
                        os._exit(1)
                self.wfile.write(b"0\\r\\n\\r\\n")
                return
            usage = {{"prompt_tokens": 7, "completion_tokens": 3}}
            answer = {{"model": alias, "path": self.path, "input": request.get("input"), "usage": usage}}
            self._send({{"weights": weights, **draft, **answer}})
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
        if request.http_range.stop is not None:  # the first bytes, for the header, when a model is added
            stop = min(request.http_range.stop, len(data))
            headers = {"Content-Range": f"bytes 0-{stop - 1}/{len(data)}"}
            return web.Response(body=data[:stop], status=206, headers=headers)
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
def nothing_reported_yet(monkeypatch):
    """Each test starts with no refusal logged: the modules' own records of what they logged are new."""
    for name, module in list(sys.modules.items()):
        if name.startswith("gramscii_network"):
            for attribute, value in list(vars(module).items()):
                if isinstance(value, reports.Once):
                    monkeypatch.setattr(module, attribute, reports.Once(value.kind))


@pytest.fixture(autouse=True)
def roomy_memory(monkeypatch):
    """Every device of the tests has 64 GiB free for a new program, whatever the machine running them has free."""
    monkeypatch.setattr(hardware, "available", lambda: 64 * GIB)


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
    """One device: the real agent, its doors on loopback, and the stand-in llama-server. Its downloads are on, as by
    default, but run only when a test calls them: the loop that fetches the plan's share is not started."""

    def __init__(
        self, me: identity.Identity, name: str, lend: str = "always", download: bool = True, real: str | None = None
    ):
        self.me = me
        binary = me.root / "llama-server"
        if real:  # the real llama-server, for tests/test_real.py
            binary = Path(real)
        else:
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

    async def network(self) -> dict:
        """The running agent's view of the network, as `status` reads it."""
        async with ClientSession() as session:
            async with session.get(f"http://127.0.0.1:{self.gateway.port}/network") as response:
                return await response.json()

    async def ask(self, model: str, messages: list | None = None, headers: dict | None = None, **fields):
        """A request of an app of this device: embeddings, or a chat with `messages` and any other `fields`."""
        path, fields = (
            ("chat/completions", {"messages": messages, **fields}) if messages else ("embeddings", {"input": "ciao"})
        )
        async with ClientSession() as session:
            async with session.post(
                f"http://127.0.0.1:{self.gateway.port}/v1/{path}", json={"model": model, **fields}, headers=headers
            ) as response:
                return response.status, response.headers.get("X-Gramscii-Network-Device"), await response.json()


def created(root, network: str, server: bool = False) -> identity.Identity:
    """A new network, its first device declared in the manifest, as `gramscii-network create` makes it."""
    return manifest.create(root, network, server, "Mac")


def paired(
    root,
    first: identity.Identity,
    server: dict | None,
    name: str = "Mac",
    kind: str = "computer",
    guest: bool = False,
) -> identity.Identity:
    """A device joined to `first`'s network the way pairing joins it, declared in the manifest."""
    key, public = identity.device_key()
    bundle = manifest.welcome(first, {"key": public, "name": name, "kind": kind}, server, guest)
    me = identity.join(root, bundle, key)
    manifest.receive(root, bundle["manifest"])
    return me
