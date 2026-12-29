"""Simulated bench instruments: what can be measured, at what cost, how noisily."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .circuit import RLCCircuit

SHORT_LOG = float(np.log(100.0))  # C multiplier above this is the code for a shorted capacitor
KINDS = ("gain", "phase", "current")
KIND_LABEL = {
    "gain": "Output voltage (gain)",
    "phase": "Output phase",
    "current": "Input current",
}
UNIT = {"gain": "dB", "phase": "deg", "current": "dB re 1 A/V"}
_DB = 20 / np.log(10)  # relative error -> dB


@dataclass(frozen=True)
class Test:
    """One diagnostic test: measure `kind` while driving the circuit at `freq` Hz."""

    __test__ = False  # tell pytest this is not a test class

    kind: str
    freq: float

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"Unknown measurement kind {self.kind!r}")
        if not np.isfinite(self.freq) or self.freq <= 0:
            raise ValueError("Test frequency must be positive")

    def same_as(self, other: "Test") -> bool:
        return self.kind == other.kind and abs(np.log(self.freq / other.freq)) < 0.02

    @property
    def label(self) -> str:
        return f"{KIND_LABEL[self.kind]} at {format_freq(self.freq)}"


@dataclass(frozen=True)
class Measurement:
    test: Test
    value: float


@dataclass(frozen=True)
class Instruments:
    """Measurement noise and test cost.

    Noise has two parts: a fixed reading error, and a small additive floor
    (`floor`, in volts for a 1 V drive) that makes weak signals harder to read.
    Costs are relative effort units. Measuring current costs most because the
    loop must be opened or a sense resistor used. They are assumptions and can
    be edited.
    """

    sigma: dict = field(default_factory=lambda: {"gain": 0.10, "phase": 1.0, "current": 0.15})
    cost: dict = field(default_factory=lambda: {"gain": 1.0, "phase": 1.5, "current": 2.5})
    floor: float = 1e-3
    noise_scale: float = 1.0

    def predict(self, kind, freq, theta, circuit: RLCCircuit):
        """Noise-free reading and noise standard deviation.

        `theta` holds log-multipliers of (R, L, C) on its last axis. `freq` must
        broadcast against theta's leading axes.
        """
        theta = np.asarray(theta, dtype=float)
        h, y_in = self._rlc(freq, theta, circuit) if isinstance(circuit, RLCCircuit) else circuit.respond(freq, theta)
        # A real meter never reads less than its own noise floor.
        mag = np.sqrt(np.abs(h) ** 2 + self.floor**2)
        if kind == "gain":
            mean = 20 * np.log10(mag)
            extra = _DB * self.floor / mag
        elif kind == "phase":
            mean = np.degrees(np.angle(h))
            extra = np.degrees(self.floor / mag)
        elif kind == "current":
            low = self.floor / circuit.z0
            y = np.sqrt(np.abs(y_in) ** 2 + low**2)
            mean = 20 * np.log10(y)
            extra = _DB * low / y
        else:
            raise ValueError(kind)
        sd = self.noise_scale * np.sqrt(self.sigma[kind] ** 2 + extra**2)
        return mean, sd

    @staticmethod
    def _rlc(freq, theta, circuit):
        """Voltage gain and input admittance of the ideal series RLC filter."""
        m = np.exp(theta)
        R, L, C = (circuit.values[i] * m[..., i] for i in range(3))
        w = 2 * np.pi * np.asarray(freq, dtype=float)
        yc = 1j * w * C
        shorted = theta[..., 2] > SHORT_LOG
        if shorted.any():  # C replaced by a small resistance, z0 / multiplier
            yc = np.where(shorted, m[..., 2] / circuit.z0, yc)
        h = 1 / (1 + (R + 1j * w * L) * yc)
        return h, yc * h

    def measure(self, test: Test, theta, circuit: RLCCircuit, rng) -> Measurement:
        """Take one noisy reading of a circuit whose true state is `theta`."""
        mean, sd = self.predict(test.kind, test.freq, np.asarray(theta), circuit)
        return Measurement(test, float(mean + sd * rng.standard_normal()))


def candidate_tests(circuit: RLCCircuit, kinds=KINDS, n_freq: int = 29, low=1 / 16, high=8.0):
    """The menu of tests that a planner may choose from."""
    freqs = circuit.f0 * np.logspace(np.log2(low), np.log2(high), n_freq, base=2)
    return [Test(k, float(f)) for k in kinds for f in freqs]


def format_freq(f: float) -> str:
    if f >= 1e6:
        return f"{f / 1e6:.3g} MHz"
    if f >= 1e3:
        return f"{f / 1e3:.3g} kHz"
    return f"{f:.3g} Hz"


def format_prob(p: float) -> str:
    """Never shows 0 % or 100 %: a model-based diagnosis is not a certainty."""
    if p > 0.999:
        return ">99.9%"
    if p < 0.001:
        return "<0.1%"
    return f"{p:.1%}"


def format_reading(kind: str, value: float) -> str:
    if kind == "gain":
        return f"{value:+.2f} dB"
    if kind == "phase":
        return f"{value:.1f}°"
    return f"{1e3 * 10 ** (value / 20):.3g} mA per V"
