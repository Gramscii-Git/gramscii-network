"""Log lines for refusals that may repeat. Each is written once, and each kind of refusal remembers at most LIMIT of
them, then says so once and writes no more: whoever varies what it sends can fill neither memory nor the log."""

import logging

log = logging.getLogger("gramscii-network")

LIMIT = 256


class Once:
    def __init__(self, kind: str):
        self.kind = kind  # what the refusals are, as the closing line names them
        self.seen: set[str] = set()

    def warn(self, report: str) -> None:
        if report in self.seen or len(self.seen) > LIMIT:
            return
        self.seen.add(report)
        if len(self.seen) > LIMIT:
            log.warning("%d %s logged: the next ones are not", LIMIT, self.kind)
        else:
            log.warning(report)
