"""The network's catalogue: the models its owners chose to serve. It starts empty. Every device keeps a copy in
catalogue.json. Without a server, copies are merged entry by entry, the latest change of each model winning, so
every device ends with the same catalogue; with a server, the server's copy is the catalogue."""

import datetime
import hashlib
import itertools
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
        "-b",
        "--batch-size",
        "-ub",
        "--ubatch-size",
        "--reasoning-format",
    }
)
VALUE = re.compile(r"[A-Za-z0-9._-]{1,32}")
# Speculative decoding: drafts taken from n-grams of the context itself, from layers of the model itself, or from a
# draft model, whose file the entry pins beside the model's own and each device gives llama-server by its own path.
# A kind is any name of llama.cpp's shape: a device takes the model only if its llama-server lists every kind it names.
SPECULATIVE = "--spec-type"
KIND = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
DRAFTING = "draft-"  # llama.cpp names draft-<name> the kinds that may draft with a draft model
DRAFT = "--spec-draft-model"
NUMBERS = frozenset(
    {
        "--spec-draft-n-max",
        "--spec-draft-n-min",
        *(
            f"--spec-ngram-{name}"
            for name in (
                "mod-n-min",
                "mod-n-max",
                "mod-n-match",
                *(
                    f"{kind}-{setting}"
                    for kind in ("simple", "map-k", "map-k4v")
                    for setting in ("size-n", "size-m", "min-hits")
                ),
            )
        ),
    }
)
NUMBER = re.compile(r"[0-9]{1,9}")
# The requests a model answers at once: each has the whole context of the entry, so its memory grows with them.
SLOTS = frozenset({"-np", "--parallel"})
MOST_SLOTS = 64
# The options an entry's arguments name.
ARGUMENTS = SWITCHES | SETTINGS | NUMBERS | SLOTS | {SPECULATIVE, "--spec-draft-p-min"}
ADMITTED = ARGUMENTS | {DRAFT}  # every option, besides the kinds of --spec-type, a model may need


def known(options: frozenset[str]) -> frozenset[str]:
    """Of the options a llama-server knows, those a model of the catalogue may need, with the kinds of speculative
    decoding it lists as "--spec-type <kind>"."""
    return frozenset(option for option in options if option in ADMITTED or option.startswith(f"{SPECULATIVE} "))


SKEW = datetime.timedelta(hours=1)  # how far ahead of this device's clock an entry may be dated


MOMENT = "%Y-%m-%dT%H:%M:%S.%fZ"


def now() -> str:
    return datetime.datetime.now(datetime.UTC).strftime(MOMENT)


@dataclass(frozen=True)
class Weights:
    """A GGUF file pinned to a revision of the hub; its sha256 names it on every device."""

    url: str
    sha256: str
    bytes: int
    cache: int  # bytes the cache of the context takes per token, from the file's header (gguf.py)

    @property
    def file(self) -> str:
        return self.url.rsplit("/", 1)[1]

    def memory(self, context: int) -> int:
        """Memory the weights need while loaded with `context` tokens in all: the weights with a tenth more, the cache
        of the whole context, which llama-server allocates when it starts, and llama.cpp's buffers."""
        return self.bytes * 11 // 10 + context * self.cache + 512 * MIB

    def __post_init__(self) -> None:
        url = re.fullmatch(
            re.escape(HUB) + rf"/{_PART}/{_PART}/resolve/[0-9a-f]{{40}}/(?:{_PART}/)*{_PART}\.gguf", self.url
        )
        if url is None:
            raise ValueError(f"{self.url!r} is not a GGUF file pinned to a revision of {HUB}")
        if not SHA256.fullmatch(self.sha256):
            raise ValueError(f"{self.sha256!r} is not a sha256 digest")
        if not (0 < self.bytes <= 1024 * GIB and 0 <= self.cache <= 16 * MIB):
            raise ValueError(
                f"{self.file}: {self.bytes} bytes and {self.cache} bytes of cache per token are out of range"
            )


@dataclass(frozen=True)
class Model:
    name: str
    url: str
    sha256: str
    bytes: int
    context: int  # tokens of context of each request it answers at once
    cache: int  # bytes the cache of the context takes per token, from the file's header (gguf.py)
    flags: tuple[str, ...]
    changed: str  # when this entry was added or removed, UTC; earlier entries come first when memory is short
    removed: bool = False
    draft: Weights | None = None  # the draft model llama-server drafts with, for a draft kind of --spec-type

    @property
    def moment(self) -> datetime.datetime:
        """When this entry was added or removed."""
        return datetime.datetime.strptime(self.changed, MOMENT).replace(tzinfo=datetime.UTC)

    @property
    def file(self) -> str:
        return self.url.rsplit("/", 1)[1]

    @property
    def weights(self) -> Weights:
        """The model's own file."""
        return Weights(self.url, self.sha256, self.bytes, self.cache)

    @property
    def files(self) -> tuple[Weights, ...]:
        """Every file the model needs on a device: its own, then its draft model's."""
        return (self.weights, *([self.draft] if self.draft else []))

    @property
    def size(self) -> int:
        """Bytes its files take on a disk."""
        return sum(weights.bytes for weights in self.files)

    @property
    def options(self) -> frozenset[str]:
        """The llama-server options its arguments name, the kinds of speculative decoding among them, and the option
        that names its draft model: a device's llama-server must know them all to load it."""
        return _options(self.flags) | ({DRAFT} if self.draft else frozenset())

    @property
    def slots(self) -> int:
        """The requests the model answers at once: the value of -np or --parallel in its arguments, 1 without."""
        return next((int(value) for flag, value in itertools.pairwise(self.flags) if flag in SLOTS), 1)

    @property
    def launch(self) -> tuple[str, ...]:
        """Its arguments as llama-server is given them, the slots left out: every device passes them itself."""
        kept, rest = [], list(self.flags)
        while rest:
            flag = rest.pop(0)
            if flag in SLOTS:
                rest.pop(0)
            elif flag in SWITCHES:
                kept.append(flag)
            else:
                kept += [flag, rest.pop(0)]
        return tuple(kept)

    @property
    def memory(self) -> int:
        """Memory the model needs while loaded: that of its weights and of its draft model's, each with the cache of
        the whole context of every slot."""
        return sum(weights.memory(self.context * self.slots) for weights in self.files)

    def __post_init__(self) -> None:
        if not NAME.fullmatch(self.name):
            raise ValueError(f"{self.name!r} is not a model name: lowercase letters, digits, '.', '_' and '-'")
        if not 0 < self.context <= 1 << 20:
            raise ValueError(f"{self.name}: {self.context} tokens of context are out of range")
        Weights(self.url, self.sha256, self.bytes, self.cache)  # its file, checked as every file is
        options = self.options  # which checks its arguments
        if sum(flag in SLOTS for flag in self.flags) > 1:
            raise ValueError(f"{self.name}: its arguments name its slots more than once")
        if self.draft and not any(option.startswith(f"{SPECULATIVE} {DRAFTING}") for option in options):
            raise ValueError(f"{self.name}: a draft model goes with a kind of {SPECULATIVE} named {DRAFTING}<name>")
        if self.moment > datetime.datetime.now(datetime.UTC) + SKEW:
            raise ValueError(f"{self.name} is dated {self.changed}, ahead of this device's clock")


def _options(flags: tuple[str, ...]) -> frozenset[str]:
    """The options `flags` name, each followed by its value as the next argument, as llama-server takes them; raises
    ValueError when one is not an option a shared catalogue may carry, with a value it may have."""
    if not all(isinstance(flag, str) for flag in flags):
        raise ValueError("the llama-server arguments are not all text")
    named = set()
    rest = list(flags)
    while rest:
        flag = rest.pop(0)
        if flag in SWITCHES:
            named.add(flag)
            continue
        if flag in ARGUMENTS and rest and _admitted(flag, value := rest.pop(0)):
            named.add(flag)
            if flag == SPECULATIVE:
                named |= {f"{SPECULATIVE} {kind}" for kind in value.split(",")}
            continue
        raise ValueError(f"the llama-server argument {flag!r} is not one a shared catalogue may carry")
    return frozenset(named)


def _admitted(flag: str, value: str) -> bool:
    if flag in SLOTS:
        return NUMBER.fullmatch(value) is not None and 1 <= int(value) <= MOST_SLOTS
    if flag == SPECULATIVE:
        return all(len(kind) <= 32 and KIND.fullmatch(kind) for kind in value.split(","))
    return (NUMBER if flag in NUMBERS else VALUE).fullmatch(value) is not None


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
        _weights(entry["draft"]) if entry.get("draft") is not None else None,
    )


def _weights(entry: dict) -> Weights:
    return Weights(entry["url"], entry["sha256"], int(entry["bytes"]), int(entry["cache"]))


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

    def holding(self, sha256: str) -> tuple[Model, Weights] | None:
        """A model one of whose files has this sha256, with that file."""
        found = ((model, weights) for model in self.models for weights in model.files if weights.sha256 == sha256)
        return next(found, None)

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
