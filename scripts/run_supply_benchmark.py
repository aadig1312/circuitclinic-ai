"""Benchmark for the medical power-supply model. Writes results/supply_benchmark.json.

    python scripts/run_supply_benchmark.py            # full run
    python scripts/run_supply_benchmark.py --quick    # small smoke run, different file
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
from circuitclinic.benchmark import FIXED_SWEEP, STRATEGIES, paired_difference, run_case, summarise, tune_fixed_list, wilson  # noqa: E402
from circuitclinic.blind_bench import BlindBench  # noqa: E402
from circuitclinic.faults import Scenario, generate_scenario  # noqa: E402
from circuitclinic.investigation import CONFIDENT, MISFIT  # noqa: E402
from circuitclinic.measurement import Instruments  # noqa: E402
from circuitclinic.supply import (DESIGN, HYPOTHESES, N_DRIFT, NAMES, SupplyModel, field_instruments, recommended_repair,  # noqa: E402
                                  run_to_end, start_verification, supply_case)

H = len(HYPOTHESES)
TRAIN, TEST = 900_000, 200_000  # training and test seeds never overlap
KEEP = ("n", "confident_correct", "confident_correct_ci", "confident_wrong", "undecided", "mean_tests", "mean_cost", "correct_by_hypothesis",
        "mean_by_kind", "mean_ms_per_step")


# Faults milder and worse than the old ranges covered.
MILD = {1: {0: (1.2, 2.0)}, 2: {1: (0.70, 0.90)}, 3: {2: (0.80, 0.95), 3: (1.3, 2.0)}}
SEVERE = {1: {0: (20, 60)}, 2: {1: (0.10, 0.25)}, 3: {2: (0.12, 0.30), 3: (10, 20)}}


def range_job(arg):
    """The same unit, diagnosed with the old narrow ranges or the wide ones."""
    group, narrow, h, i = arg
    seed = 600_000 + 1000 * h + i
    unit = generate_scenario(seed, SupplyModel(narrow=True), h)
    if group != "typical":
        rng, th = np.random.default_rng([seed, 9]), np.array(unit.theta)
        for k, (lo, hi) in (MILD if group == "mild" else SEVERE)[h].items():
            th[k] = rng.uniform(np.log(lo), np.log(hi))
        unit = Scenario(seed, h, tuple(map(float, th)), NAMES)
    return run_case("adaptive", seed, h, DESIGN, SupplyModel(narrow=narrow), scenario=unit, stop=True)


def prior_job(arg):
    factor, h, i = arg
    p = np.ones(H) if factor == "equal" else np.array(SupplyModel().prior)
    if factor != "equal":
        p[h] /= factor
    seed = 650_000 + 1000 * h + i
    unit = generate_scenario(seed, SupplyModel(), h)
    return run_case("adaptive", seed, h, DESIGN, SupplyModel(prior=tuple(p / p.sum())), scenario=unit, stop=True)


def part_choices(cases, step):
    """If you renewed the parts named by the best guess after `step` readings: was it exactly right?"""
    right = wasted = missed = 0
    for c in cases:
        true, named = set(HYPOTHESES[c["h"]]), set(HYPOTHESES[c["top"][step]])
        right, wasted, missed = right + (true == named), wasted + len(named - true), missed + bool(true - named)
    return {"n": len(cases), "exactly_right": right, "healthy_parts_renewed": wasted, "units_with_a_fault_left": missed}


def job(kw):
    kw = dict(kw)
    kw.setdefault("model", SupplyModel())
    return run_case(circuit=DESIGN, stop=True, **kw)


def batch(pool, strategy, n, base=TEST, classes=range(H), **kw):
    return pool.map(job, [dict(strategy=strategy, seed=base + 1000 * h + i, h_index=h, **kw) for h in classes for i in range(n)], chunksize=4)


def ablation_job(arg):
    """An aged capacitor diagnosed by an engine that believes ESR never changes."""
    seed, h, fixed = arg
    unit = generate_scenario(seed, SupplyModel(), h)
    return run_case("adaptive", seed, h, DESIGN, SupplyModel(fixed_esr=fixed), scenario=unit, stop=True)


def outcomes(cases):
    out = {"correct": 0, "wrong_part": 0, "undecided": 0, "flagged_misfit": 0}
    for c in cases:
        if c["fit"] < MISFIT:
            out["flagged_misfit"] += 1
        elif max(c["p_top"]) < CONFIDENT:
            out["undecided"] += 1
        else:
            out["correct" if c["top"][-1] == c["h"] else "wrong_part"] += 1
    return out | {"n": len(cases), "mean_tests": round(float(np.mean([next((j + 1 for j, p in enumerate(c["p_top"]) if p >= CONFIDENT), len(c["p_top"])) for c in cases])), 2)}


def repair_job(arg):
    seed, h, partial = arg
    inv = run_to_end(supply_case(seed, h))
    parts = HYPOTHESES[h][:-1] if partial else recommended_repair(inv.posterior)[0]
    check = run_to_end(start_verification(inv, parts))
    return {"healthy": check.scenario.h_index == 0, "signed": check.verdict().headline == "Repair verified", "tests": len(check.log)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    quick = ap.parse_args().quick
    n, n_noise, n_train, n_rep = (2, 1, 1, 1) if quick else (40, 20, 15, 25)
    t0 = time.time()

    def say(*a):
        print(*a, f"{time.time() - t0:.0f}s", flush=True)

    names = {**{k: v for k, v in STRATEGIES.items() if k != "voltage_only"}, "kit:gain": "Adaptive, voltmeter only"}
    out = {"version": __version__, "python": platform.python_version(), "numpy": np.__version__, "circuit": vars(DESIGN), "hypotheses": NAMES,
           "units_per_hypothesis": n, "strategy_names": names, "fixed_sweep": FIXED_SWEEP}
    with mp.Pool() as pool:
        seq = tune_fixed_list(pool.starmap, [(TRAIN + 1000 * h + i, h) for h in range(H) for i in range(n_train)], circuit=DESIGN, model=SupplyModel())
        out["tuned_list"], out["tuned_on_units"] = seq, n_train * H
        say("tuned", [(k, round(r, 2)) for k, r in seq])
        full = {}
        for s in names:
            cases = batch(pool, s, n, sequence=seq)
            full[s] = summarise(cases, SupplyModel)
            if s == "adaptive":
                out["part_choices"] = {"after_first_reading": part_choices(cases, 0), "at_the_end": part_choices(cases, -1),
                                       "replace_everything": {"n": n * H, "healthy_parts_renewed": sum(3 - len(set(x)) for x in HYPOTHESES) * n}}
                say("parts", out["part_choices"])
            say(s, {k: full[s][k] for k in KEEP[:6]})
        out["main"] = {s: {k: r[k] for k in KEEP} for s, r in full.items()}
        out["paired"] = {s: {"tests": paired_difference(r["stop_tests"], full["adaptive"]["stop_tests"]),
                             "cost": paired_difference(r["stop_cost"], full["adaptive"]["stop_cost"])} for s, r in full.items() if s != "adaptive"}
        out["noise"] = {"units_per_hypothesis": n_noise, "levels": [1, 2, 4], "known": {}}
        for s in ("adaptive", "optimised", "fixed", "random"):
            rows = []
            for lv in (1, 2, 4):
                r = summarise(batch(pool, s, n_noise, TEST + 50_000, sequence=seq, assumed=Instruments(noise_scale=lv)), SupplyModel)
                rows.append({k: r[k] for k in KEEP} | {"level": lv})
            out["noise"]["known"][s] = rows
            say("noise", s, [(round(r["confident_correct"], 3), round(r["mean_tests"], 2)) for r in rows])
        aged = [h for h in range(N_DRIFT) if "capacitor" in HYPOTHESES[h]]
        jobs = [(TEST + 70_000 + 1000 * h + i, h) for h in aged for i in range(n)]
        out["ablation"] = {"with_ageing_model": outcomes(pool.map(ablation_job, [(*j, False) for j in jobs], chunksize=4)),
                           "without_ageing_model": outcomes(pool.map(ablation_job, [(*j, True) for j in jobs], chunksize=4))}
        say("ablation", out["ablation"])
        out["ranges"] = {g: {m: outcomes(pool.map(range_job, [(g, m == "narrow", h, i) for h in MILD for i in range(n)], chunksize=4)) for m in ("narrow", "wide")}
                         for g in ("mild", "typical", "severe")}
        say("ranges", out["ranges"])
        out["priors"] = {str(f): outcomes(pool.map(prior_job, [(f, h, i) for h in range(H) for i in range(n_noise)], chunksize=4)) for f in (1, "equal", 10, 100)}
        say("priors", out["priors"])
        out["blind_bench"] = {"standard": outcomes(batch(pool, "adaptive", n, TEST + 300_000, actual=BlindBench(), assumed=Instruments())),
                              "field_mode": outcomes(batch(pool, "adaptive", n, TEST + 300_000, actual=BlindBench(), assumed=field_instruments())),
                              "field_mode_fixed_sweep": outcomes(batch(pool, "fixed", n, TEST + 300_000, actual=BlindBench(), assumed=field_instruments()))}
        say("blind", out["blind_bench"])

        def rate(rows):
            k = sum(r["signed"] for r in rows)
            return {"n": len(rows), "signed_off": k, "ci": wilson(k, len(rows)), "mean_tests": float(np.mean([r["tests"] for r in rows])) if rows else None}
        rec = pool.map(repair_job, [(300_000 + 1000 * h + i, h, False) for h in range(1, H) for i in range(n_rep)], chunksize=2)
        part = pool.map(repair_job, [(300_000 + 1000 * h + i, h, True) for h in range(4, N_DRIFT) for i in range(n_rep)], chunksize=2)
        out["repair"] = {"recommended_total": len(rec), "good": rate([r for r in rec if r["healthy"]]), "missed_part": rate([r for r in rec if not r["healthy"]]),
                         "partial": rate([r for r in part if not r["healthy"]])}
        say("repair", out["repair"])
    out["runtime_s"] = round(time.time() - t0)
    (ROOT / "results" / ("supply_quick.json" if quick else "supply_benchmark.json")).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
