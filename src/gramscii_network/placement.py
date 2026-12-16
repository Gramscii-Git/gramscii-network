"""Which device holds which model. Every device computes the same plan from the same facts, so the network
organises itself without anyone in charge."""

from dataclasses import dataclass, field

from .catalogue import Model
from .speed import step

# Where speed is not the measure, devices with an accelerator take models before devices that only have a processor.
RANK = {"metal": 0, "cuda": 0, "cpu": 1}


@dataclass(frozen=True)
class Device:
    id: str
    accelerator: str
    memory: int  # memory budget for models, bytes
    disk: int  # disk budget for model files, bytes
    lends: bool = True  # false when the owner never lends: the device keeps copies for itself only
    ready: frozenset[str] = frozenset()  # the models whose files are already here
    downloads: bool = True  # false when the owner turned downloads off: the device holds only the files it has
    options: frozenset[str] = frozenset()  # the options of a catalogue its llama-server knows
    speed: int = 0  # the memory it reads a second, in MB, as measured (speed.py); 0 until it answered

    def accepts(self, model: Model) -> bool:
        """Whether the device can keep the model on its own."""
        return (
            (self.downloads or model.name in self.ready)
            and model.options <= self.options
            and model.memory <= self.memory
            and model.size <= self.disk
        )


@dataclass(frozen=True)
class Plan:
    holds: dict[str, tuple[str, ...]]  # device id -> model names, in catalogue order
    homeless: tuple[str, ...]  # models no device has room for
    # model -> the device that fetches it from the hub, its first home: the other devices that keep it take it from
    # the network, so its file leaves the hub once rather than once for each of them.
    seeds: dict[str, str] = field(default_factory=dict)


def plan(devices: list[Device], models: tuple[Model, ...]) -> Plan:
    """Compare catalogue order with placing the most constrained models first. Cover as many models
    as the candidate plans allow, then prefer earlier entries and reuse ready files."""
    candidates = {model.name: [d for d in devices if d.lends and d.accepts(model)] for model in models}

    def homes(order: tuple[Model, ...], *, pack: bool) -> dict[str, Device]:
        free = {d.id: [d.memory, d.disk] for d in devices}
        chosen = {}
        for model in order:
            rooms = [d for d in candidates[model.name] if _fits(free[d.id], model)]
            if not rooms:
                continue
            home = min(
                rooms,
                key=lambda d: (
                    model.name not in d.ready,
                    0 if pack else -step(d.speed),
                    RANK[d.accelerator] if pack or not d.speed else 0,
                    free[d.id][0],
                    d.id,
                ),
            )
            chosen[model.name] = home
            _reserve(free[home.id], model)
        return chosen

    def score(chosen: dict[str, Device]) -> tuple:
        return (
            len(chosen),
            tuple(m.name in chosen for m in models),
            sum(name in d.ready for name, d in chosen.items()),
        )

    selected = homes(models, pack=False)
    if len(selected) < len(models):
        constrained = sorted(models, key=lambda m: (len(candidates[m.name]), -m.memory, -m.size))
        selected = max(selected, homes(models, pack=True), homes(tuple(constrained), pack=True), key=score)
    copies = sorted(models, key=lambda m: (m.memory, m.name))
    holds = {}
    for device in sorted(devices, key=lambda d: d.id):
        room = [device.memory, device.disk]
        names = set()
        for model in models:
            if selected.get(model.name) == device:
                _reserve(room, model)
                names.add(model.name)
        for model in copies:
            if model.name not in names and device.accepts(model) and _fits(room, model):
                _reserve(room, model)
                names.add(model.name)
        holds[device.id] = tuple(m.name for m in models if m.name in names)
    homeless = tuple(m.name for m in models if m.name not in selected)
    return Plan(holds, homeless, {name: device.id for name, device in selected.items()})


def _fits(room: list[int], model: Model) -> bool:
    return room[0] >= model.memory and room[1] >= model.size


def _reserve(room: list[int], model: Model) -> None:
    room[0] -= model.memory
    room[1] -= model.size
