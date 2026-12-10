"""The models the network may serve, read from the packaged catalogue.toml."""

import hashlib
import tomllib
from dataclasses import dataclass
from importlib import resources

MIB = 1 << 20


@dataclass(frozen=True)
class Model:
    name: str
    url: str
    sha256: str
    bytes: int
    context: int
    flags: tuple[str, ...]

    @property
    def file(self) -> str:
        return self.url.rsplit("/", 1)[1]

    @property
    def memory(self) -> int:
        """Memory the model needs while loaded: its weights, the cache of its context and llama.cpp's buffers."""
        return self.bytes * 6 // 5 + 512 * MIB


@dataclass(frozen=True)
class Catalogue:
    models: tuple[Model, ...]
    digest: str

    def get(self, name: str) -> Model | None:
        return next((model for model in self.models if model.name == name), None)


def load() -> Catalogue:
    text = resources.files(__package__).joinpath("catalogue.toml").read_bytes()
    models = tuple(
        Model(item["name"], item["url"], item["sha256"], item["bytes"], item["context"], tuple(item["flags"]))
        for item in tomllib.loads(text.decode())["model"]
    )
    if len({model.name for model in models}) != len(models):
        raise ValueError("catalogue.toml names a model twice")
    return Catalogue(models, hashlib.sha256(text).hexdigest()[:16])
