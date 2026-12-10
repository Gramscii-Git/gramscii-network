"""The network's catalogue: the models its owners chose to serve. It starts empty. Every device keeps a copy in
catalogue.json. Without a server, copies are merged entry by entry, the latest change of each model winning, so
every device ends with the same catalogue; with a server, the server's copy is the catalogue."""

import datetime
import hashlib
import json
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from .reports import Once

MIB = 1 << 20
GIB = 1 << 30
HUB = "https://huggingface.co"  # where every model of a catalogue comes from

# A catalogue travels between devices, so an entry may reach only its own model file: a name that stays a plain file
# name, a file pinned in a repository of the hub, and llama-server arguments that name no file or path.
NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
_PART = r"[A-Za-z0-9][A-Za-z0-9_.-]*"
SHA256 = re.compile(r"[0-9a-f]{64}")
SWITCHES = frozenset({"--embedding", "--embeddings", "--reranking", "--rerank", "--jinja", "--no-webui"})
SETTINGS = frozenset(
    {
        "--pooling",
        "-fa",
        "--flash-attn",
        "-ctk",
        "--cache-type-k",
        "-ctv",
        "--cache-type-v",
        "-np",
        "--parallel",
        "-b",
        "--batch-size",
        "-ub",
        "--ubatch-size",
        "--reasoning-format",
    }
)
VALUE = re.compile(r"[A-Za-z0-9._-]{1,32}")
SKEW = datetime.timedelta(hours=1)  # how far ahead of this device's clock an entry may be dated


MOMENT = "%Y-%m-%dT%H:%M:%S.%fZ"


def now() -> str:
    return datetime.datetime.now(datetime.UTC).strftime(MOMENT)


@dataclass(frozen=True)
class Model:
    name: str
    url: str
    sha256: str
    bytes: int
    context: int
    cache: int  # bytes the cache of the context takes per token, from the file's header (gguf.py)
    flags: tuple[str, ...]
    changed: str  # when this entry was added or removed, UTC; earlier entries come first when memory is short
    removed: bool = False

    @property
    def moment(self) -> datetime.datetime:
        """When this entry was added or removed."""
        return datetime.datetime.strptime(self.changed, MOMENT).replace(tzinfo=datetime.UTC)

    @property
    def file(self) -> str:
        return self.url.rsplit("/", 1)[1]

    @property
    def memory(self) -> int:
        """Memory the model needs while loaded: its weights with a tenth more, the cache of its whole context, which
        llama-server allocates when it starts, and llama.cpp's buffers."""
        return self.bytes * 11 // 10 + self.context * self.cache + 512 * MIB

    def __post_init__(self) -> None:
        if not NAME.fullmatch(self.name):
            raise ValueError(f"{self.name!r} is not a model name: lowercase letters, digits, '.', '_' and '-'")
        url = re.fullmatch(
            re.escape(HUB) + rf"/{_PART}/{_PART}/resolve/[0-9a-f]{{40}}/(?:{_PART}/)*{_PART}\.gguf", self.url
        )
        if url is None:
            raise ValueError(f"{self.url!r} is not a GGUF file pinned to a revision of {HUB}")
        if not SHA256.fullmatch(self.sha256):
            raise ValueError(f"{self.sha256!r} is not a sha256 digest")
        if not (0 < self.bytes <= 1024 * GIB and 0 < self.context <= 1 << 20 and 0 <= self.cache <= 16 * MIB):
            raise ValueError(
                f"{self.name}: {self.bytes} bytes, {self.context} tokens of context and {self.cache} bytes of cache"
                " per token are out of range"
            )
        _check_arguments(self.flags)
        if self.moment > datetime.datetime.now(datetime.UTC) + SKEW:
            raise ValueError(f"{self.name} is dated {self.changed}, ahead of this device's clock")


def _check_arguments(flags: tuple[str, ...]) -> None:
    if not all(isinstance(flag, str) for flag in flags):
        raise ValueError("the llama-server arguments are not all text")
    rest = list(flags)
    while rest:
        flag, has_value, value = rest.pop(0).partition("=")
        if flag in SWITCHES and not has_value:
            continue
        if flag in SETTINGS:
            if not has_value and rest:
                value = rest.pop(0)
            if VALUE.fullmatch(value):
                continue
        raise ValueError(f"the llama-server argument {flag!r} is not one a shared catalogue may carry")


def _model(entry: dict) -> Model:
    return Model(
        entry["name"],
        entry["url"],
        entry["sha256"],
        int(entry["bytes"]),
        int(entry["context"]),
        int(entry["cache"]),
        tuple(entry["flags"]),
        entry["changed"],
        bool(entry.get("removed", False)),
    )


@dataclass(frozen=True)
class Catalogue:
    entries: tuple[Model, ...]  # every entry, removed ones included, by name

    @property
    def models(self) -> tuple[Model, ...]:
        """The models the network serves, in the order they joined the catalogue."""
        return tuple(sorted((m for m in self.entries if not m.removed), key=lambda m: (m.changed, m.name)))

    @property
    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.export(), sort_keys=True).encode()).hexdigest()[:16]

    def get(self, name: str) -> Model | None:
        return next((model for model in self.models if model.name == name), None)

    def by_sha256(self, sha256: str) -> Model | None:
        return next((model for model in self.models if model.sha256 == sha256), None)

    def export(self) -> list[dict]:
        return [asdict(model) for model in self.entries]

    def put(self, model: Model) -> "Catalogue":
        return merge(self, Catalogue((model,)))

    def remove(self, name: str) -> "Catalogue":
        model = self.get(name)
        if model is None:
            raise SystemExit(f"The catalogue has no model {name!r}.")
        return self.put(replace(model, changed=now(), removed=True))


def merge(*catalogues: Catalogue) -> Catalogue:
    latest: dict[str, Model] = {}
    for catalogue in catalogues:
        for model in catalogue.entries:
            held = latest.get(model.name)
            if held is None or (model.changed, model.removed, model.sha256) > (held.changed, held.removed, held.sha256):
                latest[model.name] = model
    return Catalogue(tuple(latest[name] for name in sorted(latest)))


_refused = Once("refused catalogue entries")


def imported(entries: list[dict], who: str | None = None) -> Catalogue:
    """Entries as another device, `who`, or catalogue.json gives them; an entry that breaks the rules above is left
    out, and so is everything when they are not a list."""
    if not isinstance(entries, list):
        _refused.warn(f"a catalogue that is not a list refused: {type(entries).__name__}", who)
        return Catalogue(())
    models = []
    for entry in entries:
        try:
            models.append(_model(entry))
        except KeyError as missing:
            _refused.warn(f"catalogue entry {entry.get('name')!r} refused: it has no {missing}", who)
        except (TypeError, ValueError, OverflowError) as refusal:
            _refused.warn(f"catalogue entry refused: {refusal}", who)
    return Catalogue(tuple(sorted(models, key=lambda model: model.name)))


def load(root: Path) -> Catalogue:
    path = root / "catalogue.json"
    return imported(json.loads(path.read_text())) if path.exists() else Catalogue(())


def save(root: Path, catalogue: Catalogue) -> None:
    root.mkdir(parents=True, exist_ok=True)
    path = root / "catalogue.json"
    partial = path.with_name("catalogue.json.part")
    partial.write_text(json.dumps(catalogue.export(), indent=1) + "\n")
    partial.replace(path)
