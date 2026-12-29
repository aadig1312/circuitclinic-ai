"""Compare real bench readings with the digital twin."""
from __future__ import annotations

import numpy as np

from .circuit import RLCCircuit, admittance


def predicted_gain(f, circuit: RLCCircuit, winding: float, sense: float):
    """|Vout/Vin| with Vout taken across C plus the sense resistor."""
    f = np.asarray(f, dtype=float)
    total = circuit.R + winding + sense
    return np.abs(admittance(f, total, circuit.L, circuit.C) * (1 / (2j * np.pi * f * circuit.C) + sense))


def compare(circuit: RLCCircuit, rows, winding: float = 0.0, sense: float = 0.0) -> list[dict]:
    """rows: dicts with "freq", "vin", "vout" and optionally "vsense" (volts across the sense resistor).

    The winding and sense resistances are in series with R, so they are added to it.
    `vin` must be measured at the circuit's input, which removes the effect of the
    generator's own output resistance. `vout` is measured to ground, so it is the
    voltage across the capacitor plus the sense resistor.
    """
    R = circuit.R + winding + sense
    out = []
    for r in rows:
        f, vin, vout, vs = (r.get(k) for k in ("freq", "vin", "vout", "vsense"))
        if not all(isinstance(x, (int, float)) and np.isfinite(x) and x > 0 for x in (f, vin, vout)):
            continue
        got, want = 20 * np.log10(vout / vin), 20 * np.log10(predicted_gain(f, circuit, winding, sense))
        row = {"freq": float(f), "gain_measured": float(got), "gain_predicted": float(want), "gain_error": float(got - want)}
        if sense > 0 and isinstance(vs, (int, float)) and np.isfinite(vs) and vs > 0:
            i, j = vs / sense / vin, abs(admittance(f, R, circuit.L, circuit.C))
            row |= {"current_measured": float(1e3 * i), "current_predicted": float(1e3 * j), "current_error": float(20 * np.log10(i / j))}
        out.append(row)
    return out


def summary(rows) -> dict:
    e = np.array([r["gain_error"] for r in rows])
    c = np.array([r["current_error"] for r in rows if "current_error" in r])
    return {"n": len(e), "mean_abs_db": float(np.abs(e).mean()), "worst_db": float(np.abs(e).max()),
            "n_current": len(c), "current_mean_abs_db": float(np.abs(c).mean()) if len(c) else None}
