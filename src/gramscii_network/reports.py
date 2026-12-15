"""Log lines for refusals that may repeat. Each kind of refusal logs each one once an hour and at most LIMIT of them
for each device that showed its certificate, and LIMIT for the rest together; past that it counts them, says so, and
logs the count when the hour ends. Whoever varies what it sends fills neither memory nor the log, cannot keep what
follows out of it, and a device cannot spend another's share. A line is cut to LENGTH characters and kept on one
line, since part of it may come from elsewhere."""

import logging
import time

from aiohttp import web

log = logging.getLogger("gramscii-network")

LIMIT = 256
LENGTH = 300
WINDOW = 3600  # seconds


class Once:
    def __init__(self, kind: str):
        self.kind = kind  # what the refusals are, as the lines about them name them
        self.seen: dict[str | None, set[str]] = {}  # by device, None for refusals of no device a certificate shows
        self.unlogged: dict[str | None, int] = {}
        self.since = time.monotonic()

    def warn(self, report: str, who: str | None = None) -> None:
        """Logs `report` unless it was logged this hour. `who` is the device whose certificate showed it is the one
        refused; only such a device may be named, as the devices with a certificate are the network's few."""
        if time.monotonic() - self.since >= WINDOW:
            for device, count in self.unlogged.items():
                log.warning("%d more %s%s in the last hour, not logged", count, self.kind, _of(device))
            self.seen, self.unlogged, self.since = {}, {}, time.monotonic()
        report = "".join(c if c.isprintable() else "?" for c in report[:LENGTH]) + (" (cut)" * (len(report) > LENGTH))
        seen = self.seen.setdefault(who, set())
        if report in seen:
            return
        if len(seen) < LIMIT:
            seen.add(report)
            log.warning(report)
            return
        if who not in self.unlogged:
            log.warning("%d %s%s logged this hour: the next ones are counted", LIMIT, self.kind, _of(who))
        self.unlogged[who] = self.unlogged.get(who, 0) + 1


def _of(device: str | None) -> str:
    return f" of device {device}" if device else ""


_failures = Once("requests that failed")


@web.middleware
async def contained(request: web.Request, handler) -> web.StreamResponse:
    """A request whose handling fails gets a refusal in JSON, as /v1 clients read them, and the failure reaches the
    log as any refusal does: a body of another shape, sent by whoever reaches a door, fills neither."""
    try:
        return await handler(request)
    except web.HTTPException:
        raise
    except Exception as failure:  # noqa: BLE001 - every failure a request causes is answered, none stops a door
        _failures.warn(f"{request.method} {request.path} failed: {failure!r}")
        body = {"error": {"message": "this request could not be handled", "type": "internal_error"}}
        return web.json_response(body, status=500)
