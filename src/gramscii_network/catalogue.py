"""The network's catalogue: the models its owners chose to serve. It starts empty. Every device keeps a copy in
catalogue.json. Without a server, copies are merged entry by entry, the latest change of each model winning, so
every device ends with the same catalogue; with a server, the server's copy is the catalogue."""

import datetime
import hashlib
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

MIB = 1 << 20


def now() -> str:
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


@dataclass(frozen=True)
class Model:
    name: str
    url: str
    sha256: str
    bytes: int
    context: int
    flags: tuple[str, ...]
    changed: str  # when this entry was added or removed, UTC; earlier entries come first when memory is short
    removed: bool = False

    @property
    def file(self) -> str:
        return self.url.rsplit("/", 1)[1]

    @property
    def memory(self) -> int:
        """Memory the model needs while loaded: its weights, the cache of its context and llama.cpp's buffers."""
        return self.bytes * 6 // 5 + 512 * MIB


def _model(entry: dict) -> Model:
    return Model(
        entry["name"],
        entry["url"],
        entry["sha256"],
        int(entry["bytes"]),
        int(entry["context"]),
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

    def by_file(self, file: str) -> Model | None:
        return next((model for model in self.models if model.file == file), None)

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


def imported(entries: list[dict]) -> Catalogue:
    return Catalogue(tuple(sorted((_model(entry) for entry in entries), key=lambda model: model.name)))


def load(root: Path) -> Catalogue:
    path = root / "catalogue.json"
    return imported(json.loads(path.read_text())) if path.exists() else Catalogue(())


def save(root: Path, catalogue: Catalogue) -> None:
    root.mkdir(parents=True, exist_ok=True)
    path = root / "catalogue.json"
    partial = path.with_name("catalogue.json.part")
    partial.write_text(json.dumps(catalogue.export(), indent=1) + "\n")
    partial.replace(path)
