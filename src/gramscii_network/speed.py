"""The plan compares measured bandwidth in steps that double. The gateway compares measured generation rates.
Zero denotes a device or model without a measurement."""

import json
import logging
import math
import statistics
from pathlib import Path

from . import identity
from .catalogue import Model

log = logging.getLogger("gramscii-network")

KEPT = "speed.json"  # the measures, kept across restarts so a restart does not change the plan
SAMPLES = 16  # the last answers of each model a measure is made of
WRITTEN = 16  # tokens an answer writes at least to be measured: a shorter one is mostly waiting


def step(figure: float) -> int:
    """Zero stays distinct from a measured speed below one."""
    return max(int(figure), 1).bit_length() if figure else 0


def _positive(rate) -> bool:
    return isinstance(rate, int | float) and not isinstance(rate, bool) and math.isfinite(rate) and rate > 0


def checked(speed, rates) -> bool:
    """Whether a figure and paces another device gave are of the right shape."""
    return (
        type(speed) is int
        and speed >= 0
        and isinstance(rates, dict)
        and all(isinstance(name, str) and _positive(rate) for name, rate in rates.items())
    )


class Speed:
    """The measures of this device: the pace of the last answers of each model it served."""

    def __init__(self, root: Path):
        self.path = root / KEPT
        self.samples: dict[str, list[float]] = {}
        self.sizes: dict[str, int] = {}
        try:
            held = json.loads(self.path.read_text())
        except FileNotFoundError:
            return
        except ValueError as error:
            raise ValueError(f"Cannot read speed measurements in {self.path}: {error}") from error
        if (
            not isinstance(held, dict)
            or not isinstance(held.get("samples"), dict)
            or not isinstance(held.get("sizes"), dict)
        ):
            raise ValueError(f"Expected samples and sizes in {self.path}")
        samples, sizes = held["samples"], held["sizes"]
        if samples.keys() != sizes.keys() or any(
            type(sizes[name]) is not int
            or sizes[name] <= 0
            or not isinstance(rates, list)
            or not rates
            or not all(_positive(rate) for rate in rates)
            for name, rates in samples.items()
        ):
            raise ValueError(f"Invalid model sizes or speed measurements in {self.path}")
        self.samples = {name: rates[-SAMPLES:] for name, rates in samples.items()}
        self.sizes = sizes

    def observe(self, model: Model, tokens_per_second: float | None, written: int) -> None:
        """An answer this device's llama-server gave, with the pace llama-server's timings give."""
        if tokens_per_second is None or written < WRITTEN or not math.isfinite(tokens_per_second):
            return
        if tokens_per_second <= 0:
            return
        self.samples[model.name] = [*self.samples.get(model.name, []), tokens_per_second][-SAMPLES:]
        self.sizes[model.name] = model.size
        try:
            identity.store(self.path, json.dumps({"samples": self.samples, "sizes": self.sizes}).encode(), secret=False)
        except OSError as error:
            log.error("Cannot save speed measurements to %s: %s", self.path, error)

    def rates(self) -> dict[str, float]:
        """Each measured model's pace: the middle of its last answers, so one slow answer moves nothing."""
        return {name: round(statistics.median(rates), 1) for name, rates in self.samples.items() if rates}

    def figure(self) -> int:
        """The memory this device reads a second, in MB: the middle of what each measured model says; 0 unmeasured."""
        figures = [rate * self.sizes[name] / 1e6 for name, rate in self.rates().items()]
        figures = [figure for figure in figures if figure > 0]
        return int(statistics.median(figures)) if figures else 0
