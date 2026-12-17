"""Pairing a new device, as Bluetooth does with numeric comparison: both screens show the same six digits and the
owner of the device already in the network confirms they match. The two devices agree a key by X25519; the new
device commits to its half, and to its request (the public key it wants certified, its name and its kind), before
seeing the other's half, so a device in the middle can neither pick keys that make the digits match nor change the
request. Only after the confirmation does the certificate travel, encrypted with the agreed key by AES-GCM, which a
phone's browser computes too."""

import asyncio
import base64
import hashlib
import json
import os
from collections.abc import Awaitable, Callable

from aiohttp import ClientSession, ClientTimeout, web
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from .manifest import check_request
from .reports import contained

WINDOW = 180  # seconds an invitation stays open
SERVICE = "_gramscii-pair._tcp.local."


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def _unb64(text: str) -> bytes:
    return base64.b64decode(text.encode(), validate=True)


def _agree(own: X25519PrivateKey, other: bytes, transcript: bytes) -> tuple[bytes, str]:
    shared = own.exchange(X25519PublicKey.from_public_bytes(other))
    material = HKDF(hashes.SHA256(), 36, salt=transcript, info=b"gramscii-network pairing").derive(shared)
    number = int.from_bytes(material[32:], "big") % 1_000_000
    return material[:32], f"{number // 1000:03d} {number % 1000:03d}"


def _public(key: X25519PrivateKey) -> bytes:
    return key.public_key().public_bytes_raw()


class Invitation:
    """One device may pair through an invitation; it closes after a pairing, a refusal or WINDOW seconds."""

    def __init__(self, bundle: Callable[[dict], dict], confirm: Callable[[str, dict], Awaitable[bool]]):
        self.bundle = bundle
        self.confirm = confirm
        self.key = X25519PrivateKey.generate()
        self.commitment: bytes | None = None
        self.done = asyncio.get_running_loop().create_future()
        self.revealing = False

    def app(self) -> web.Application:
        app = web.Application(middlewares=[contained])
        app.router.add_post("/commit", self._commit)
        app.router.add_post("/reveal", self._reveal)
        return app

    def _finish(self, paired: bool) -> None:
        if not self.done.done():
            self.done.set_result(paired)

    async def _commit(self, request: web.Request) -> web.Response:
        try:
            commitment = _unb64((await request.json())["commitment"])
        except (ValueError, KeyError, TypeError, AttributeError):
            return web.json_response({"error": "the commitment is not read"}, status=400)
        if len(commitment) != 32:
            return web.json_response({"error": "bad commitment"}, status=400)
        if self.commitment is not None or self.done.done():
            return web.json_response({"error": "this invitation is already in use"}, status=409)
        self.commitment = commitment
        return web.json_response({"public": _b64(_public(self.key))})

    async def _reveal(self, request: web.Request) -> web.Response:
        if self.commitment is None or self.done.done() or self.revealing:
            return web.json_response({"error": "no pairing in progress"}, status=409)
        self.revealing = True
        try:
            return await self._paired(request)
        finally:
            self._finish(False)  # whatever went wrong, the invitation closes: it admits one device, once

    async def _approved(self, digits: str, wanted: dict) -> bool:
        """Closing the invitation ends a pending decision before the listener shuts down."""
        if self.done.done():
            return False
        decision = asyncio.ensure_future(self.confirm(digits, wanted))
        try:
            await asyncio.wait((self.done, decision), return_when=asyncio.FIRST_COMPLETED)
            return not self.done.done() and decision.result()
        finally:
            if not decision.done():
                decision.cancel()
                await asyncio.gather(decision, return_exceptions=True)

    async def _paired(self, request: web.Request) -> web.Response:
        try:
            data = await request.json()
            other, nonce, asked = _unb64(data["public"]), _unb64(data["nonce"]), data["request"]
            if len(other) != 32 or not isinstance(asked, str):
                raise ValueError("a key of another size, or a request that is not text")
        except (ValueError, KeyError, TypeError, AttributeError):
            return web.json_response({"error": "the reveal is not read"}, status=400)
        if hashlib.sha256(other + nonce + asked.encode()).digest() != self.commitment:
            return web.json_response({"error": "the request does not match its commitment"}, status=403)
        try:
            wanted = json.loads(asked)
            check_request(wanted)
        except (ValueError, TypeError, AttributeError) as refusal:
            return web.json_response({"error": f"the request is not valid: {refusal}"}, status=400)
        transcript = self.commitment + _public(self.key) + other
        key, digits = _agree(self.key, other, transcript)
        if not await self._approved(digits, wanted):
            return web.json_response({"error": "refused on the other device"}, status=403)
        bundle = self.bundle(wanted)
        sealed_nonce = os.urandom(12)
        box = AESGCM(key).encrypt(sealed_nonce, json.dumps(bundle).encode(), transcript)
        self._finish(True)
        return web.json_response({"nonce": _b64(sealed_nonce), "box": _b64(box)})


async def join(base: str, request: dict, show: Callable[[str], None], ssl=None) -> dict:
    """Pairs with the invitation at `base` (http://address:port) with `request`: the PEM public key to certify
    ("key"), this device's name and its kind. `show` displays the digits to compare. Returns the bundle."""
    key = X25519PrivateKey.generate()
    nonce = os.urandom(32)
    asked = json.dumps(request, sort_keys=True)
    commitment = hashlib.sha256(_public(key) + nonce + asked.encode()).digest()
    async with ClientSession(timeout=ClientTimeout(total=WINDOW + 30)) as session:
        async with session.post(f"{base}/commit", json={"commitment": _b64(commitment)}, ssl=ssl) as response:
            answer = await response.json()
            if response.status != 200:
                raise SystemExit(f"Pairing refused: {answer['error']}")
        other = _unb64(answer["public"])
        transcript = commitment + other + _public(key)
        sealing, digits = _agree(key, other, transcript)
        show(digits)
        reveal = {"public": _b64(_public(key)), "nonce": _b64(nonce), "request": asked}
        async with session.post(f"{base}/reveal", json=reveal, ssl=ssl) as response:
            answer = await response.json()
            if response.status != 200:
                raise SystemExit(f"Pairing refused: {answer['error']}")
    opened = AESGCM(sealing).decrypt(_unb64(answer["nonce"]), _unb64(answer["box"]), transcript)
    return json.loads(opened)
