"""Module 2 - circuit digital twin.

Series RLC low-pass circuit, output taken across the capacitor:

    Vin --- R --- L ---+--- Vout
                       C
                      GND

    H(jw) = Vout/Vin = 1 / (1 - w^2 L C + j w R C)
    Y(jw) = I/Vin    = j w C * H(jw)

Every function accepts NumPy arrays, so thousands of candidate circuits can be
simulated in one call.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

COMPONENTS = ("R", "L", "C")


@dataclass(frozen=True)
class RLCCircuit:
    """Nominal (design) values in ohm, henry and farad."""

    R: float = 100.0
    L: float = 10e-3
    C: float = 100e-9

    def __post_init__(self):
        for name in COMPONENTS:
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a positive number, got {value}")

    @property
    def f0(self) -> float:
        """Resonant frequency in Hz."""
        return 1.0 / (2 * np.pi * np.sqrt(self.L * self.C))

    @property
    def z0(self) -> float:
        """Characteristic impedance in ohm."""
        return float(np.sqrt(self.L / self.C))

    @property
    def Q(self) -> float:
        """Quality factor."""
        return self.z0 / self.R

    @property
    def values(self) -> np.ndarray:
        return np.array([self.R, self.L, self.C])

    def scaled(self, multipliers) -> "RLCCircuit":
        """The same circuit with each component multiplied by a factor."""
        r, l, c = np.asarray(multipliers, dtype=float)
        return RLCCircuit(self.R * r, self.L * l, self.C * c)


def transfer_function(f, R, L, C):
    """Complex voltage gain Vout/Vin at frequency f (Hz)."""
    w = 2 * np.pi * np.asarray(f, dtype=float)
    return 1.0 / ((1 - w**2 * L * C) + 1j * w * R * C)


def admittance(f, R, L, C):
    """Complex input current per volt of drive, I/Vin (A/V)."""
    w = 2 * np.pi * np.asarray(f, dtype=float)
    return 1j * w * C * transfer_function(f, R, L, C)


def magnitude_db(h):
    return 20 * np.log10(np.abs(h))


def phase_deg(h):
    """Phase in degrees. For this circuit it always lies in (-180, 0]."""
    return np.degrees(np.angle(h))


def frequency_grid(circuit: RLCCircuit, points: int = 400, low=1 / 20, high=12.0):
    """Log-spaced frequencies around the resonance, for plotting."""
    return circuit.f0 * np.logspace(np.log10(low), np.log10(high), points)
