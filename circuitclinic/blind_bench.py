"""A test bench that does NOT share the AI's equations.

Every unit is simulated by ngspice with effects the AI knows nothing about:
winding capacitance and core loss in the choke, a capacitor built as a ladder
(so its ESR and capacitance change with frequency) with lead inductance, a load
up to 5 % off, and meter offsets. Used only for evaluation, never by the app.
"""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .measurement import Instruments, Measurement


def netlist(theta, circuit, rng, freqs) -> str:
    rs, l, c, esr = circuit.values * np.exp(theta)
    load = circuit.Rload * rng.uniform(0.95, 1.05)
    core = rng.uniform(30, 100) * 2 * np.pi * circuit.f0 * circuit.L  # loss resistance across the choke
    share, inner = rng.uniform(0.6, 0.8), rng.uniform(0.5, 1.5)  # ladder split and inner resistance
    points = " ".join(f"{f:.10g}" for f in freqs)
    return f"""* blind unit
V1 in 0 DC 0 AC 1
R1 in a {rs:.10g}
L1 a out {l:.10g}
Rcore a out {core:.10g}
Cw a out {rng.uniform(20e-12, 200e-12):.6g}
Lesl out x {rng.uniform(5e-9, 20e-9):.6g}
Resr x y {esr:.10g}
Ca y 0 {c * share:.10g}
Rin y z {inner * esr:.10g}
Cb z 0 {c * (1 - share):.10g}
Rl out 0 {load:.10g}
.control
set wr_singlescale
set numdgt=10
foreach f {points}
  ac lin 1 $f $f
  wrdata o_$f.txt v(out) i(V1)
end
quit
.endc
.end
"""


class BlindBench(Instruments):
    """Readings come from ngspice plus meter offsets and noise."""

    _cache = {}

    def _unit(self, theta, circuit):
        key = tuple(np.round(theta, 9))
        if key not in self._cache:
            self._cache.clear()
            self._cache[key] = (np.random.default_rng(abs(hash(key)) % 2**32), {})
            rng = self._cache[key][0]
            self._cache[key] += ({"gain": rng.uniform(-0.1, 0.1), "phase": rng.uniform(-1, 1), "current": rng.uniform(-0.2, 0.2)}, int(rng.integers(2**32)))
        return self._cache[key]

    def _solve(self, theta, circuit, freq, unit):
        done = unit[1]
        if freq not in done:
            with tempfile.TemporaryDirectory() as d:
                (Path(d) / "u.cir").write_text(netlist(theta, circuit, np.random.default_rng(unit[3]), [freq]).replace("o_$f", "o"))
                subprocess.run(["ngspice", "-b", "u.cir"], cwd=d, capture_output=True, timeout=60, check=False)
                a = np.atleast_2d(np.loadtxt(Path(d) / "o.txt"))[0]
            done[freq] = (a[1] + 1j * a[2], -(a[3] + 1j * a[4]))
        return done[freq]

    def measure(self, test, theta, circuit, rng):
        unit = self._unit(np.asarray(theta), circuit)
        h, y = self._solve(np.asarray(theta), circuit, test.freq, unit)

        class Solved:  # hands the ngspice answer to the normal instrument code
            f0, z0 = circuit.f0, circuit.z0

            @staticmethod
            def respond(freq, theta):
                return np.asarray(h), np.asarray(y)
        m = super().measure(test, theta, Solved, rng)
        return Measurement(test, m.value + unit[2][test.kind])
