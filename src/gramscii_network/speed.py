"""How fast a device answers, measured from its own answers rather than guessed from its kind. A language model reads
about all of its weights for every token it writes, so the tokens a second a model writes, times its size, give the
memory a device reads a second: a figure of the device, which sets how fast any model would run there. Until a device
has answered, its accelerator gives a guess.

The plan uses the figure in steps that double, so figures that wander with the load move no model file; the gateway
uses each model's own measured pace where it has one, and the figure divided by the model's size where it has not."""

import json
import math
import statistics
from pathlib import Path

from .catalogue import Model

KEPT = "speed.json"  # the measures, kept across restarts so a restart does not change the plan
SAMPLES = 16  # the last answers of each model a measure is made of
WRITTEN = 16  # tokens an answer writes at least to be measured: a shorter one is mostly waiting
# Memory read a second, in MB, where nothing was measured: a graphics card, the memory of Apple Silicon, a processor.
GUESS = {"cuda": 500_000, "metal": 120_000, "cpu": 30_000}


def step(figure: int) -> int:
    """A figure in steps that double: two devices a step apart differ by about twice."""
    return max(int(figure), 1).bit_length()


def pace(model: Model, speed: int, rates: dict[str, float], accelerator: str) -> float:
    """The tokens a second a device writes with the model: measured where it answered with it, else its figure, or
    the guess for its accelerator, divided by the model's size."""
    return rates.get(model.name) or (speed or GUESS[accelerator]) * 1e6 / max(model.size, 1)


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
        try:
            held = json.loads(self.path.read_text())
            self.samples: dict[str, list[float]] = {
                str(name): [float(rate) for rate in rates][-SAMPLES:] for name, rates in held["samples"].items()
            }
            self.sizes: dict[str, int] = {str(name): int(size) for name, size in held["sizes"].items()}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            self.samples, self.sizes = {}, {}

    def observe(self, model: Model, tokens_per_second: float | None, written: int) -> None:
        """An answer this device's llama-server gave, with the pace llama-server's timings give."""
        if tokens_per_second is None or written < WRITTEN or not math.isfinite(tokens_per_second):
            return
        if tokens_per_second <= 0:
            return
        self.samples[model.name] = [*self.samples.get(model.name, []), tokens_per_second][-SAMPLES:]
        self.sizes[model.name] = model.size
        try:
            self.path.write_text(json.dumps({"samples": self.samples, "sizes": self.sizes}))
        except OSError:
            pass

    def rates(self) -> dict[str, float]:
        """Each measured model's pace: the middle of its last answers, so one slow answer moves nothing."""
        return {name: round(statistics.median(rates), 1) for name, rates in self.samples.items() if rates}

    def figure(self) -> int:
        """The memory this device reads a second, in MB: the middle of what each measured model says; 0 unmeasured."""
        figures = [rate * self.sizes.get(name, 0) / 1e6 for name, rate in self.rates().items()]
        figures = [figure for figure in figures if figure > 0]
        return int(statistics.median(figures)) if figures else 0
