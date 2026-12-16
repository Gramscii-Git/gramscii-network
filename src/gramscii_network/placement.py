"""Which device holds which model. Every device computes the same plan from the same facts, so the network
organises itself without anyone in charge."""

from dataclasses import dataclass, field

from .catalogue import Model
from .speed import GUESS, step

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

    @property
    def step(self) -> int:
        """How fast it answers, in steps that double: measured, else guessed from its accelerator."""
        return step(self.speed or GUESS[self.accelerator])


@dataclass(frozen=True)
class Plan:
    holds: dict[str, tuple[str, ...]]  # device id -> model names, in catalogue order
    homeless: tuple[str, ...]  # models no device has room for
    # model -> the device that fetches it from the hub, its first home: the other devices that keep it take it from
    # the network, so its file leaves the hub once rather than once for each of them.
    seeds: dict[str, str] = field(default_factory=dict)


def plan(devices: list[Device], models: tuple[Model, ...]) -> Plan:
    """First every model, earliest in the catalogue first, gets one home: a lending device that already has its file,
    so no file travels again, and among those or else among all, the fastest, and among equally fast ones the one
    with the least room that still fits it, so the large rooms stay free for the large models. When going by speed
    would leave a model without a home that going by room alone would place, the plan goes by room alone. Then every
    device fills what room is left with copies of the smallest models, which keeps frequent small work on the device
    that asks for it. A device that does not download takes only the models whose files it already has, and none
    takes a model whose options its llama-server does not know."""
    fast = _plan(devices, models, by_speed=True)
    if not fast.homeless:
        return fast
    packed = _plan(devices, models, by_speed=False)
    return fast if len(fast.homeless) <= len(packed.homeless) else packed


def _plan(devices: list[Device], models: tuple[Model, ...], by_speed: bool) -> Plan:
    free = {device.id: [device.memory, device.disk] for device in devices}
    holds: dict[str, set[str]] = {device.id: set() for device in devices}

    def fits(device: Device, model: Model) -> bool:
        if not device.downloads and model.name not in device.ready:
            return False
        if not model.options <= device.options:
            return False
        return free[device.id][0] >= model.memory and free[device.id][1] >= model.size

    def put(device: Device, model: Model) -> None:
        holds[device.id].add(model.name)
        free[device.id][0] -= model.memory
        free[device.id][1] -= model.size

    homeless = []
    seeds: dict[str, str] = {}
    for model in models:
        rooms = [device for device in devices if device.lends and fits(device, model)]
        if not rooms:
            homeless.append(model.name)
            continue
        home = min(
            rooms,
            key=lambda device: (
                model.name not in device.ready,
                -device.step if by_speed else RANK[device.accelerator],
                free[device.id][0],
                device.id,
            ),
        )
        put(home, model)
        seeds[model.name] = home.id
    for device in sorted(devices, key=lambda device: device.id):
        for model in sorted(models, key=lambda model: (model.memory, model.name)):
            if model.name not in holds[device.id] and fits(device, model):
                put(device, model)
    order = [model.name for model in models]
    return Plan(
        {device_id: tuple(name for name in order if name in names) for device_id, names in holds.items()},
        tuple(homeless),
        seeds,
    )
