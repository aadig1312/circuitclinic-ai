"""Module 1 - fault scenario generator and the fault hypotheses.

A hypothesis states WHICH components are faulty and how. There are 13:
  * 8 drift hypotheses: healthy, three single, three double and one triple drift;
  * 5 hard faults, one at a time: a break in the series path (R or L open),
    C open, R shorted, L shorted, C shorted.

R open and L open are ONE hypothesis on purpose. The two parts are in series, so
a break in either one gives identical readings at the terminals. A power-off
continuity check across each part is needed to tell which one it is.

Component state is a multiplier on the nominal value. In log space:
  * a good part follows a normal distribution truncated at the tolerance limit;
  * a faulty part is uniform between the fault threshold and the largest modelled
    drift, upwards or downwards with equal probability.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import truncnorm

from .circuit import COMPONENTS
from .measurement import SHORT_LOG  # noqa: F401  (documents the C-short code used below)

HYPOTHESES = ((), ("R",), ("L",), ("C",), ("R", "L"), ("R", "C"), ("L", "C"), ("R", "L", "C"))
N_DRIFT = len(HYPOTHESES)

# name, suspect parts, coordinate that is changed, range of its log-multiplier.
# A shorted capacitor uses the C coordinate above SHORT_LOG as a code for "a
# resistor of z0 / multiplier in place of C"; see Instruments.predict.
HARD_FAULTS = (
    ("Open in series path (R or L)", ("R", "L"), 0, np.log(1e4), np.log(1e7)),
    ("C open", ("C",), 2, np.log(1e-5), np.log(1e-3)),
    ("R short", ("R",), 0, np.log(1e-3), np.log(1e-2)),
    ("L short", ("L",), 1, np.log(1e-4), np.log(1e-2)),
    ("C short", ("C",), 2, np.log(1.6e2), np.log(3e4)),
)
SERIES_OPEN = N_DRIFT
HYPOTHESES = HYPOTHESES + tuple(h[1] for h in HARD_FAULTS)
FAULTY = np.array([[c in h for c in COMPONENTS] for h in HYPOTHESES])
FULL_NAME = {"R": "resistor", "L": "inductor", "C": "capacitor"}


def hypothesis_name(h) -> str:
    return "Healthy" if not h else " + ".join(h) + (" fault" if len(h) == 1 else " faults")


HYPOTHESIS_NAMES = tuple(hypothesis_name(h) for h in HYPOTHESES[:N_DRIFT]) + tuple(h[0] for h in HARD_FAULTS)


@dataclass(frozen=True)
class FaultModel:
    """Prior knowledge about parts and faults."""

    tolerance: float = 0.05
    max_factor: float = 2.5
    prior: tuple = (0.17, 0.1275, 0.1275, 0.1275, 0.085, 0.085, 0.085, 0.0425, 0.03, 0.03, 0.03, 0.03, 0.03)

    def __post_init__(self):
        if not 0 < self.tolerance <= 0.2:
            raise ValueError("tolerance must be between 0 and 20 %")
        if len(self.prior) != len(HYPOTHESES):
            raise ValueError("prior needs one value per hypothesis")
        if abs(sum(self.prior) - 1) > 1e-9 or min(self.prior) <= 0:
            raise ValueError("prior must be positive and sum to 1")
        if self.max_factor <= self.min_factor:
            raise ValueError("max_factor must exceed the fault threshold")

    # What the rest of the engine needs to know about this family of circuits.
    # Another circuit only has to supply the same attributes (see supply.py).
    names = HYPOTHESIS_NAMES
    hypotheses = HYPOTHESES
    n_drift = N_DRIFT

    @property
    def min_factor(self) -> float:
        """Smallest drift that counts as a fault: three times the tolerance."""
        return 1 + 3 * self.tolerance

    @property
    def _limits(self):
        return np.log(1 + self.tolerance), np.log(self.min_factor), np.log(self.max_factor)

    def sample(self, h_index: int, n: int, rng) -> np.ndarray:
        """Draw n log-multiplier triples for one hypothesis."""
        t, lo, hi = self._limits
        good = truncnorm.rvs(-3, 3, scale=t / 3, size=(n, 3), random_state=rng)
        if h_index >= N_DRIFT:
            _, _, axis, a, b = HARD_FAULTS[h_index - N_DRIFT]
            good[:, axis] = rng.uniform(a, b, n)
            return good
        bad = rng.uniform(lo, hi, (n, 3)) * rng.choice([-1.0, 1.0], (n, 3))
        return np.where(FAULTY[h_index], bad, good)

    def log_density(self, theta) -> np.ndarray:
        """log p(theta | hypothesis) for theta shaped (13, n, 3); returns (13, n)."""
        t, lo, hi = self._limits
        a = np.abs(theta)
        s = t / 3
        norm = np.log(s * np.sqrt(2 * np.pi) * 0.9973002039367398)
        with np.errstate(divide="ignore"):
            good = np.where(a <= t, -0.5 * (theta / s) ** 2 - norm, -np.inf)
            bad = np.where((a >= lo) & (a <= hi), -np.log(2 * (hi - lo)), -np.inf)
        out = np.where(FAULTY[:, None, :], bad, good).sum(-1)
        for k, (_, _, axis, low, high) in enumerate(HARD_FAULTS):
            x = theta[N_DRIFT + k, :, axis]
            hard = np.where((x >= low) & (x <= high), -np.log(high - low), -np.inf)
            others = [i for i in range(3) if i != axis]
            out[N_DRIFT + k] = hard + good[N_DRIFT + k][:, others].sum(-1)
        return out


@dataclass(frozen=True)
class Scenario:
    """A simulated unit under test. `theta` and `h_index` are the hidden truth."""

    seed: int
    h_index: int = field(repr=False)
    theta: tuple = field(repr=False)
    names: tuple = field(default=HYPOTHESIS_NAMES, repr=False)

    @property
    def truth_name(self) -> str:
        return self.names[self.h_index]

    @property
    def open_part(self) -> str:
        """Which part is really broken when the series path is open (hidden)."""
        return str(np.random.default_rng([self.seed, 6]).choice(["R", "L"]))

    @property
    def multipliers(self) -> np.ndarray:
        return np.exp(np.array(self.theta))


def generate_scenario(seed: int, model: FaultModel | None = None, h_index: int | None = None) -> Scenario:
    """Create a repeatable scenario. The same seed always gives the same unit."""
    model = model or FaultModel()
    rng = np.random.default_rng([seed, 1])
    drawn = int(rng.choice(len(model.prior), p=model.prior))
    h = drawn if h_index is None else int(h_index)
    return Scenario(seed, h, tuple(float(x) for x in model.sample(h, 1, rng)[0]), model.names)


def noise_rng(seed: int, step: int):
    """Independent, repeatable noise stream for measurement number `step`."""
    return np.random.default_rng([seed, 2, step])
