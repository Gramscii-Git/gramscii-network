"""A single local Studio window. Only the launching browser receives the session secret."""

import asyncio
import contextlib
import json
import secrets
import signal
import sys
import webbrowser

from aiohttp import WSMsgType, web

from .. import identity, reports
from .workspace import ASSETS, Workspace, computer


async def converse(socket, root):
    queue = asyncio.Queue()
    workspace = Workspace(root, queue.put_nowait)
    await socket.send_json({"computer": await asyncio.to_thread(computer, root), "settings": workspace.settings})

    async def write():
        while True:
            await socket.send_json(await queue.get())

    async def follow_chat():
        while True:
            await asyncio.sleep(workspace.settings["refresh_ms"] / 1000)
            try:
                await workspace.operate({"action": "refresh"})
            except (SystemExit, Exception) as error:
                queue.put_nowait({"notice": str(error) or type(error).__name__})
                return

    async def execute(command):
        watcher = asyncio.create_task(follow_chat()) if command["action"] == "chat" else None
        try:
            await workspace.operate(command)
        except (SystemExit, Exception) as error:
            queue.put_nowait({"error": str(error) or type(error).__name__})
        finally:
            if watcher:
                watcher.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await watcher
            queue.put_nowait({"done": command["action"]})

    def cancel_question():
        if workspace.question and not workspace.question.done():
            workspace.question.cancel()

    worker = None
    current = None
    writer = asyncio.create_task(write())
    try:
        async for message in socket:
            if message.type != WSMsgType.TEXT:
                break
            command = json.loads(message.data)
            action = command["action"]
            if action == "quit":
                break
            if action == "answer":
                question = workspace.question
                if question and not question.done():
                    question.set_result(command["value"])
            elif action == "cancel":
                if worker and not worker.done():
                    cancel_question()
                    worker.cancel()
            elif action == "share" and current == "chat":
                try:
                    await workspace.operate(command)
                    await workspace.operate({"action": "refresh"})
                except (SystemExit, Exception) as error:
                    queue.put_nowait({"notice": str(error) or type(error).__name__})
            elif worker is None or worker.done():
                current = action
                worker = asyncio.create_task(execute(command))
            else:
                queue.put_nowait({"error": "Finish the current operation first."})
    finally:
        cancel_question()
        tasks = [writer] if worker is None else [writer, worker]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def application(root, secret, closed):
    active = False

    @web.middleware
    async def local(request, handler):
        port = request.transport.get_extra_info("sockname")[1]
        host = f"127.0.0.1:{port}"
        if request.host != host:
            raise web.HTTPForbidden()
        if request.path == "/session" and request.headers.get("Origin") != f"http://{host}":
            raise web.HTTPForbidden()
        return await handler(request)

    async def connect(request):
        nonlocal active
        offered = request.headers.get("Sec-WebSocket-Protocol", "")
        if active or not secrets.compare_digest(offered.encode(), secret.encode()):
            raise web.HTTPForbidden()
        socket = web.WebSocketResponse(protocols=[secret])
        if not socket.can_prepare(request).ok:
            raise web.HTTPBadRequest()
        active = True
        try:
            await socket.prepare(request)
            await converse(socket, root)
        finally:
            await socket.close()
            closed.set()
        return socket

    async def asset(request):
        name = request.path[1:] or "index.html"
        return web.FileResponse(
            ASSETS / name,
            headers={
                "Cache-Control": "no-store",
                "Referrer-Policy": "no-referrer",
                "X-Content-Type-Options": "nosniff",
                "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; "
                f"connect-src 'self' ws://{request.host}; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
            },
        )

    app = web.Application(middlewares=[reports.contained, local])
    for path in ("/", "/studio.js", "/studio.css", "/en.json"):
        app.router.add_get(path, asset)
    app.router.add_get("/session", connect)
    return app


async def launch(native):
    loop = asyncio.get_running_loop()
    closed = asyncio.Event()
    secret = secrets.token_urlsafe()
    runner = web.AppRunner(application(identity.home(), secret, closed), access_log=None)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        url = f"http://127.0.0.1:{runner.addresses[0][1]}/#{secret}"
        loop.add_signal_handler(signal.SIGTERM, closed.set)
        if native:
            loop.add_reader(sys.stdin.fileno(), closed.set)
            print(url, flush=True)
        elif not await asyncio.to_thread(webbrowser.open, url):
            raise SystemExit("Studio could not open the system browser.")
        await closed.wait()
    finally:
        if native:
            loop.remove_reader(sys.stdin.fileno())
        loop.remove_signal_handler(signal.SIGTERM)
        await runner.cleanup()
