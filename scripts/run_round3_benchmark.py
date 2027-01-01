"""Round 3 experiments: guess-and-replace against proof, and circuits the AI was not designed around.

    python scripts/run_round3_benchmark.py            # full run, writes results/round3.json
    python scripts/run_round3_benchmark.py --quick    # small smoke run, prints only
"""
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(var, "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from circuitclinic.benchmark import wilson  # noqa: E402
from circuitclinic.duel import duel  # noqa: E402
from circuitclinic.supply import HYPOTHESES, random_design, run_to_end, supply_case  # noqa: E402

H = len(HYPOTHESES)


def duel_job(arg):
    h, i = arg
    _, g, p = duel(1_500_000 + 1000 * h + i, h)
    return {name: {"first": s.first_time, "fixed": s.fixed, "wasted": len(s.wasted), "rounds": len(s.rounds), "readings": s.readings} for name, s in (("guess", g), ("prove", p))}


def design_job(arg):
    d, h = arg
    circuit = random_design(np.random.default_rng([1_700_000, d]))
    inv = run_to_end(supply_case(1_700_000 + 100 * d + h, h, circuit=circuit))
    v = inv.verdict()
    right = int(inv.posterior.probabilities.argmax()) == h
    return d, h, ("correct" if right else "wrong") if v.status == "confirmed" else "flagged" if v.status == "misfit" else "undecided", len(inv.log)


def main():
    quick = "--quick" in sys.argv
    t0 = time.time()
    with mp.Pool() as pool:
        rows = pool.map(duel_job, [(h, i) for h in range(1, H) for i in range(2 if quick else 40)], chunksize=2)
        out = {"units": len(rows), "duel": {}}
        for k in ("guess", "prove"):
            x = [r[k] for r in rows]
            first = sum(r["first"] for r in x)
            out["duel"][k] = {"fixed_first_time": first, "ci": wilson(first, len(x)), "fixed_in_the_end": sum(r["fixed"] for r in x), "healthy_parts_renewed": sum(r["wasted"] for r in x),
                              "units_with_waste": sum(r["wasted"] > 0 for r in x), "mean_rounds": float(np.mean([r["rounds"] for r in x])), "mean_readings": float(np.mean([r["readings"] for r in x]))}
        print(out, f"{time.time() - t0:.0f}s", flush=True)
        nd = 4 if quick else 40
        res = pool.map(design_job, [(d, h) for d in range(nd) for h in range(H)], chunksize=2)
        n = len(res)
        count = {s: sum(r[2] == s for r in res) for s in ("correct", "wrong", "undecided", "flagged")}
        out["designs"] = {"circuits": nd, "units": n, **count, "ci": wilson(count["correct"], n), "mean_tests": float(np.mean([r[3] for r in res])),
                          "correct_per_circuit": [sum(r[2] == "correct" for r in res if r[0] == d) for d in range(nd)]}
        print(out["designs"], f"{time.time() - t0:.0f}s", flush=True)
    if not quick:
        (ROOT / "results" / "round3.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
