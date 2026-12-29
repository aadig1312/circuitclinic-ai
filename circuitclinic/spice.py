"""Optional cross-check with ngspice (free, open-source circuit simulator).

The application never needs ngspice. If it is installed, this module runs a real
AC analysis so that the Python digital twin can be verified independently.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .circuit import RLCCircuit


def available() -> bool:
    return shutil.which("ngspice") is not None


def netlist(circuit: RLCCircuit, f_start: float, f_stop: float, per_decade: int, out: str) -> str:
    return f"""* Series RLC low-pass, output across C
V1 in 0 DC 0 AC 1
R1 in a {circuit.R:.12g}
L1 a out {circuit.L:.12g}
C1 out 0 {circuit.C:.12g}
.control
set wr_singlescale
set numdgt=12
ac dec {per_decade} {f_start:.12g} {f_stop:.12g}
wrdata {out} v(out) i(V1)
quit
.endc
.end
"""


def ac_analysis(circuit: RLCCircuit, f_start: float, f_stop: float, per_decade: int = 50):
    """Return (frequency, Vout/Vin, I/Vin) computed by ngspice."""
    if not available():
        raise RuntimeError("ngspice is not installed")
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "rlc.cir").write_text(netlist(circuit, f_start, f_stop, per_decade, "out.txt"))
        run = subprocess.run(["ngspice", "-b", "rlc.cir"], cwd=d, capture_output=True, text=True, timeout=60)
        path = Path(d) / "out.txt"
        if not path.exists():
            raise RuntimeError(f"ngspice failed: {run.stdout[-500:]} {run.stderr[-500:]}")
        a = np.loadtxt(path)
    # SPICE counts current INTO the source's + terminal, hence the minus sign.
    return a[:, 0], a[:, 1] + 1j * a[:, 2], -(a[:, 3] + 1j * a[:, 4])
