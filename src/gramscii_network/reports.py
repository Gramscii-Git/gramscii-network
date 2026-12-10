"""Log lines for refusals that may repeat. Each kind of refusal logs each one once an hour and at most LIMIT of them;
past that it counts them, says so, and logs the count when the hour ends: whoever varies what it sends fills neither
memory nor the log, and cannot keep what follows out of it."""

import logging
import time

log = logging.getLogger("gramscii-network")

LIMIT = 256
WINDOW = 3600  # seconds


class Once:
    def __init__(self, kind: str):
        self.kind = kind  # what the refusals are, as the lines about them name them
        self.seen: set[str] = set()
        self.unlogged = 0
        self.since = time.monotonic()

    def warn(self, report: str) -> None:
        """Logs `report` unless it was logged this hour."""
        if time.monotonic() - self.since >= WINDOW:
            if self.unlogged:
                log.warning("%d more %s in the last hour, not logged", self.unlogged, self.kind)
            self.seen, self.unlogged, self.since = set(), 0, time.monotonic()
        if report in self.seen:
            return
        if len(self.seen) < LIMIT:
            self.seen.add(report)
            log.warning(report)
            return
        if not self.unlogged:
            log.warning("%d %s logged this hour: the next ones are counted", LIMIT, self.kind)
        self.unlogged += 1
