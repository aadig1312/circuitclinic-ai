"""Run the full benchmark and write results/benchmark.json.

    python scripts/run_benchmark.py            # full run
    python scripts/run_benchmark.py --quick    # small smoke run, different file
"""
import argparse
import json
import multiprocessing as mp
import os
import platform
import sys
import time
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(var, "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from circuitclinic import __version__  # noqa: E402
from circuitclinic.benchmark import (BUDGET, FIXED_SWEEP, STRATEGIES, paired_difference,  # noqa: E402
                                     run_case, summarise, tune_fixed_list, wilson)
from circuitclinic.equipment import PROFILE, equipment_investigation  # noqa: E402
from circuitclinic.faults import HYPOTHESES, HYPOTHESIS_NAMES, N_DRIFT, FaultModel, Scenario, generate_scenario  # noqa: E402
from circuitclinic.investigation import CONFIDENT, MISFIT  # noqa: E402
from circuitclinic.measurement import Instruments  # noqa: E402
from circuitclinic.repair import recommended_repair, start_verification  # noqa: E402

H = len(HYPOTHESES)
KITS = ("gain", "gain+phase", "gain+current", "gain+phase+current")

LEVELS = [1, 2, 4]  # multiples of the normal noise
TRAIN, TEST = 900_000, 100_000  # training and test seeds never overlap


def job(kw):
    return run_case(circuit=PROFILE.circuit, **kw)


def batch(pool, strategy, per_class, base, **kw):
    jobs = [dict(strategy=strategy, seed=base + 1000 * h + i, h_index=h, **kw)
            for h in range(H) for i in range(per_class)]
    return pool.map(job, jobs, chunksize=4)


def finish(inv):
    test = inv.first_test
    while True:
        inv.record(inv.simulate(test), "planner")
        if inv.verdict().status != "open":
            return inv
        test = inv.ranking[0].test


def repair_case(arg):
    seed, h, partial = arg
    inv = finish(equipment_investigation(generate_scenario(seed, FaultModel(), h)))
    parts = HYPOTHESES[h][:-1] if partial else recommended_repair(inv.posterior).parts
    check = finish(start_verification(inv, parts))
    return {"healthy": check.scenario.h_index == 0, "signed_off": check.verdict().headline == "Repair verified", "tests": len(check.log)}


def repair_study(pool, n):
    def rate(rows):
        k = sum(r["signed_off"] for r in rows)
        return {"n": len(rows), "signed_off": k, "ci": wilson(k, len(rows)), "mean_tests": float(np.mean([r["tests"] for r in rows])) if rows else None}
    rec = pool.map(repair_case, [(300_000 + 1000 * h + i, h, False) for h in range(1, H) for i in range(n)], chunksize=4)
    part = pool.map(repair_case, [(300_000 + 1000 * h + i, h, True) for h in range(4, N_DRIFT) for i in range(n)], chunksize=4)
    return {"recommended_total": len(rec), "good": rate([r for r in rec if r["healthy"]]), "missed_part": rate([r for r in rec if not r["healthy"]]),
            "partial": rate([r for r in part if not r["healthy"]])}


def gap_study(pool, per_component):
    """Units the fault model does NOT cover: one part drifted 7-13 %, which is
    beyond the 5 % tolerance but below the 15 % fault threshold."""
    rng = np.random.default_rng(5)
    good = FaultModel()
    jobs = []
    for i in range(3):
        for k in range(per_component):
            theta = good.sample(0, 1, rng)[0]
            theta[i] = np.log(rng.uniform(1.07, 1.13)) * rng.choice([-1, 1])
            seed = 700_000 + 1000 * i + k
            jobs.append(dict(strategy="adaptive", seed=seed, h_index=i + 1,
                             scenario=Scenario(seed, i + 1, tuple(map(float, theta)))))
    res = pool.map(job, jobs, chunksize=4)
    kinds = {"flagged_misfit": 0, "undecided": 0, "healthy": 0, "drifted_part": 0, "other_fault": 0}
    for c in res:
        reached = [k for k, p in enumerate(c["p_top"]) if p >= CONFIDENT]
        if c["fit"] < MISFIT:
            kinds["flagged_misfit"] += 1
        elif not reached:
            kinds["undecided"] += 1
        else:
            h = c["top"][reached[0]]
            kinds["healthy" if h == 0 else "drifted_part" if h == c["h"] else "other_fault"] += 1
    return {"n": len(res), "counts": kinds}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    n_main, n_noise, n_train = (2, 1, 1) if a.quick else (40, 15, 15)
    t0 = time.time()
    out = {"version": __version__, "python": platform.python_version(), "numpy": np.__version__,
           "budget": BUDGET, "units_per_hypothesis": n_main, "strategy_names": STRATEGIES,
           "fixed_sweep": FIXED_SWEEP, "hypotheses": HYPOTHESIS_NAMES,
           "circuit": vars(PROFILE.circuit)}
    with mp.Pool() as pool:
        units = [(TRAIN + 1000 * h + i, h) for h in range(H) for i in range(n_train)]
        seq = tune_fixed_list(pool.starmap, units, circuit=PROFILE.circuit)
        print("tuned list", [(k, round(r, 2)) for k, r in seq], f"{time.time() - t0:.0f}s", flush=True)
        out["tuned_list"] = seq
        lists = {lv: seq if lv == 1 else tune_fixed_list(pool.starmap, units, noise=lv, circuit=PROFILE.circuit) for lv in LEVELS}
        out["tuned_lists_by_noise"] = {str(k): v for k, v in lists.items()}
        out["tuned_on_units"] = n_train * H
        main_res, raw = {}, {}
        for s in STRATEGIES:
            raw[s] = batch(pool, s, n_main, TEST, sequence=seq, stop=s == "voltage_only")
            main_res[s] = summarise(raw[s])
            print(s, {k: v for k, v in main_res[s].items() if not k.startswith("stop")}, f"{time.time() - t0:.0f}s", flush=True)
        out["main"] = main_res
        out["paired"] = {s: {"tests": paired_difference(main_res[s]["stop_tests"], main_res["adaptive"]["stop_tests"]),
                             "cost": paired_difference(main_res[s]["stop_cost"], main_res["adaptive"]["stop_cost"])}
                         for s in STRATEGIES if s != "adaptive"}
        # Noise study. "known": the engine is told the real noise level.
        # "unknown": the engine still assumes level 1, a deliberate model error.
        out["noise"] = {"units_per_hypothesis": n_noise, "levels": LEVELS, "known": {}, "unknown": {}}
        for mode in ("known", "unknown"):
            for s in ("adaptive", "optimised", "fixed", "random"):
                rows = []
                for level in out["noise"]["levels"]:
                    real = Instruments(noise_scale=level)
                    kw = dict(assumed=real if mode == "known" else Instruments(), actual=real)
                    r = summarise(batch(pool, s, n_noise, TEST + 50_000,
                                        sequence=lists[level] if mode == "known" else seq, stop=True, **kw))
                    rows.append({k: v for k, v in r.items() if not k.startswith("stop")} | {"level": level})
                out["noise"][mode][s] = rows
                print(mode, s, [(r["level"], round(r["confident_correct"], 3), round(r["confident_wrong"], 3),
                                 round(r["mean_tests"], 2)) for r in rows], f"{time.time() - t0:.0f}s", flush=True)
        out["kits"] = {}
        for kit in KITS:
            r = main_res["adaptive"] if kit == "gain+phase+current" else main_res["voltage_only"] if kit == "gain+phase" else summarise(
                batch(pool, "kit:" + kit, n_main, TEST, stop=True))
            out["kits"][kit] = {k: r[k] for k in ("n", "confident_correct", "confident_correct_ci", "confident_wrong", "undecided", "mean_tests",
                                                 "correct_by_hypothesis", "mean_by_kind")}
            print(kit, out["kits"][kit], f"{time.time() - t0:.0f}s", flush=True)
        out["repair"] = repair_study(pool, 3 if a.quick else 30)
        print("repair", out["repair"], f"{time.time() - t0:.0f}s", flush=True)
        out["gap"] = gap_study(pool, 5 if a.quick else 60)
        print("gap", out["gap"], flush=True)
    out["runtime_s"] = round(time.time() - t0)
    name = "benchmark_quick.json" if a.quick else "benchmark.json"
    (ROOT / "results" / name).write_text(json.dumps(out, indent=1))
    if not a.quick:
        slim = [{k: c[k] for k in ("strategy", "seed", "h", "top", "p_top")} for s in raw for c in raw[s]]
        (ROOT / "results" / "benchmark_cases.json").write_text(json.dumps(slim))
    print("done", out["runtime_s"], "s")


if __name__ == "__main__":
    main()
