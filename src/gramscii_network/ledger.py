"""What this device's gateway and door did since the device started, as counts and never as content: the requests of
its apps and phones by the device that answered each, the requests it answered for each other device, the tokens
every answer says it read and wrote, and how many requests went to another copy, waited or were refused."""

import re
from collections import Counter
from dataclasses import asdict, dataclass

# The token counts an answer gives: Chat Completions and embeddings name them one way, Responses and Messages another.
# A streamed chat answer gives them only when the app asks for them (stream_options.include_usage); llama-server's
# timings, in the last piece of every answer, give them always, the prompt in two parts: read anew and from its cache.
_COUNTS = re.compile(
    rb'"(prompt_tokens|input_tokens|completion_tokens|output_tokens|prompt_n|cache_n|predicted_n)"\s*:\s*(\d+)'
)
_PACE = re.compile(rb'"predicted_per_second"\s*:\s*([0-9][0-9.eE+-]*)')  # tokens a second, in the timings
_READ = (b"prompt_tokens", b"input_tokens")
_WRITTEN = (b"completion_tokens", b"output_tokens")

# What the gateway and the door count besides the answers, in the order `status` shows them.
EVENTS = (
    "elsewhere",  # answered by another copy because every slot of the first was taken
    "queued",  # answered after waiting in a copy whose slots were all taken, as none had one free
    "waited",  # answered after waiting for the busy devices that hold the model
    "refused_busy",  # refused once those devices stayed busy for the whole wait
    "refused",  # refused at once: no device that may answer holds the model or could load it
    "declined",  # requests of other devices this device declined before answering
)


class Tokens:
    """The token counts of one answer, read as it passes, streamed or whole: the last count of each kind it gives,
    those of its usage when it gives them, else those of llama-server's timings."""

    def __init__(self) -> None:
        self._counts: dict[bytes, int] = {}
        self.pace: float | None = None  # tokens a second llama-server wrote the answer at, from its timings
        self._carry = b""  # the end of what passed, where a count cut between two pieces begins

    def feed(self, chunk: bytes) -> None:
        text = self._carry + chunk
        for name, value in _COUNTS.findall(text):
            self._counts[name] = int(value)
        for value in _PACE.findall(text):
            try:
                self.pace = float(value)
            except ValueError:
                pass
        self._carry = text[-64:]

    def _usage(self, names: tuple[bytes, ...]) -> int | None:
        return next((self._counts[name] for name in names if name in self._counts), None)

    @property
    def read(self) -> int:
        usage = self._usage(_READ)
        return usage if usage is not None else self._counts.get(b"prompt_n", 0) + self._counts.get(b"cache_n", 0)

    @property
    def written(self) -> int:
        usage = self._usage(_WRITTEN)
        return usage if usage is not None else self._counts.get(b"predicted_n", 0)


@dataclass
class Account:
    requests: int = 0
    read: int = 0  # tokens of the prompts
    written: int = 0  # tokens of the answers

    def add(self, tokens: Tokens) -> None:
        self.requests += 1
        self.read += tokens.read
        self.written += tokens.written


class Ledger:
    def __init__(self) -> None:
        self.answered: dict[str, Account] = {}  # the device that answered this device's apps and phones -> its account
        self.lent: dict[str, Account] = {}  # the device this one answered -> its account
        self.events: Counter[str] = Counter()
        self.longest = 0.0  # seconds of the longest wait for busy devices

    def answered_by(self, device: str, tokens: Tokens) -> None:
        self.answered.setdefault(device, Account()).add(tokens)

    def lent_to(self, device: str, tokens: Tokens) -> None:
        self.lent.setdefault(device, Account()).add(tokens)

    def waited(self, seconds: float) -> None:
        self.longest = max(self.longest, seconds)

    def export(self, names: dict[str, str]) -> dict:
        def book(accounts: dict[str, Account]) -> list[dict]:
            return [
                {"device": device, "name": names.get(device, "?"), **asdict(account)}
                for device, account in sorted(accounts.items(), key=lambda item: -item[1].requests)
            ]

        return {
            "answered": book(self.answered),
            "lent": book(self.lent),
            **{event: self.events[event] for event in EVENTS},
            "longest_wait": round(self.longest, 1),
        }
