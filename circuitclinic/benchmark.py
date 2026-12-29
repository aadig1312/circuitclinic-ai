"""Module 5 - benchmark: adaptive testing against fixed and random testing.

Every strategy receives the SAME hidden units, the SAME first reading and the
SAME inference engine. Only the choice of the next test differs, so any
difference in the results is caused by test selection alone.
"""
from __future__ import annotations

import time

import numpy as np

from .circuit import RLCCircuit
from .faults import FaultModel, generate_scenario, noise_rng
from .inference import FaultPosterior
from .investigation import CONFIDENT
from .lookahead import plan
from .measurement import Instruments, Test, candidate_tests
from .planner import expected_information_gain, rank_tests

BUDGET = 8

# A sensible manual routine: sweep out from resonance, alternating voltage and
# current, with some phase readings. Frequencies are multiples of f0.
FIXED_SWEEP = (("gain", 1.0), ("current", 1.0), ("gain", 0.5), ("current", 0.5),
               ("gain", 2.0), ("current", 2.0), ("phase", 0.5), ("phase", 2.0))

STRATEGIES = {
    "adaptive": "Adaptive (CircuitClinic)",
    "optimised": "Best fixed list (tuned offline)",
    "fixed": "Fixed frequency sweep",
    "random": "Random tests",
    "voltage_only": "Adaptive, voltage gain and phase only",
}


def run_case(strategy: str, seed: int, h_index: int, circuit=None, model=None, assumed=None,
             actual=None, budget: int = BUDGET, sequence=None, n_particles: int = 1000,
             scenario=None, stop: bool = False) -> dict:
    """Run one hidden unit to the full budget and record the state after each test."""
    circuit, model = circuit or RLCCircuit(), model or FaultModel()
    assumed = assumed or Instruments()  # what the engine believes about noise
    actual = actual or assumed  # what the bench really does
    scenario = scenario or generate_scenario(seed, model, h_index)
    post = FaultPosterior(circuit, model, assumed, n_particles)
    pick_rng = np.random.default_rng([seed, 4])
    menu = candidate_tests(circuit)
    test = Test("gain", circuit.f0)
    top, p_top, p_true, costs, tests, seconds = [], [], [], [], [], []
    for step in range(budget):
        m = actual.measure(test, scenario.theta, circuit, noise_rng(seed, step))
        t0 = time.perf_counter()
        post.update(m)
        p = post.probabilities
        top.append(int(p.argmax()))
        p_top.append(float(p.max()))
        p_true.append(float(p[h_index]))
        costs.append(assumed.cost[test.kind])
        tests.append((test.kind, round(test.freq / circuit.f0, 4)))
        if step + 1 < budget:
            done = [d.test for d in post.data]
            if strategy == "adaptive":
                test = rank_tests(post)[0].test
            elif strategy == "lookahead":
                test = plan(post)[0].first.test
            elif strategy == "voltage_only":
                test = rank_tests(post, ("gain", "phase"))[0].test
            elif strategy.startswith("kit:"):
                test = rank_tests(post, tuple(strategy[4:].split("+")))[0].test
            elif strategy == "random":
                left = [t for t in menu if not any(t.same_as(d) for d in done)]
                test = left[pick_rng.integers(len(left))]
            else:
                seq = FIXED_SWEEP if strategy == "fixed" else sequence
                kind, ratio = seq[step + 1]
                test = Test(kind, ratio * circuit.f0)
        seconds.append(time.perf_counter() - t0)
        if stop and p_top[-1] >= CONFIDENT:  # the result cannot change under the stopping rule
            for x in (top, p_top, p_true, costs, tests):
                x.extend([x[-1]] * (budget - step - 1))
            break
    return {"strategy": strategy, "seed": seed, "h": h_index, "top": top, "p_top": p_top,
            "p_true": p_true, "fit": post.fit_p_value(), "cost": costs, "tests": tests, "seconds": seconds}


def average_gain(prefix, seed: int, h_index: int, noise: float = 1.0, circuit=None, model=None):
    """EIG per cost of every candidate test for one training unit, after the
    tests in `prefix` have been done on it."""
    circuit, model, ins = circuit or RLCCircuit(), model or FaultModel(), Instruments(noise_scale=noise)
    scenario = generate_scenario(seed, model, h_index)
    post = FaultPosterior(circuit, model, ins)
    for k, (kind, ratio) in enumerate(prefix):
        post.update(ins.measure(Test(kind, ratio * circuit.f0), scenario.theta, circuit, noise_rng(seed, k)))
    menu = candidate_tests(circuit)
    bits = expected_information_gain(post, menu)
    # Below 0.02 bits is numerical background: units already diagnosed must not steer the list.
    return np.where(bits < 0.02, 0.0, bits) / np.array([ins.cost[t.kind] for t in menu])


def tune_fixed_list(pool_map, units, budget: int = BUDGET, noise: float = 1.0, circuit=None, model=None):
    """The strongest fair opponent: ONE list for all units, tuned offline.

    Built greedily on separate training units with the same information measure
    as the adaptive planner. It lacks only the ability to react to the readings
    of the unit on the bench, so comparing against it isolates adaptivity.
    """
    circuit = circuit or RLCCircuit()
    menu = [(t.kind, t.freq / circuit.f0) for t in candidate_tests(circuit)]
    seq = [("gain", 1.0)]
    while len(seq) < budget:
        score = np.mean(pool_map(average_gain, [(tuple(seq), s, h, noise, circuit, model) for s, h in units]), axis=0)
        if score.max() <= 0:  # nothing left to tune: continue with the manual sweep
            seq += [t for t in FIXED_SWEEP if t not in seq][:budget - len(seq)]
            break
        for i in np.argsort(-score):
            if not any(k == menu[i][0] and abs(np.log(r / menu[i][1])) < 0.02 for k, r in seq):
                seq.append((menu[i][0], float(menu[i][1])))
                break
    return seq


def wilson(k: int, n: int, z: float = 1.96):
    """95 % confidence interval for a proportion."""
    if n == 0:
        return (float("nan"),) * 2
    p, d = k / n, 1 + z**2 / n
    mid = (p + z**2 / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return max(0.0, float(mid - half)), min(1.0, float(mid + half))


def summarise(cases: list[dict], model=FaultModel) -> dict:
    """Summary of many runs of one strategy."""
    n = len(cases)
    h = np.array([c["h"] for c in cases])
    top = np.array([c["top"] for c in cases])
    p_top = np.array([c["p_top"] for c in cases])
    cost = np.cumsum([c["cost"] for c in cases], axis=1)
    right = top == h[:, None]
    budget = top.shape[1]
    # Stopping rule: name the fault as soon as one hypothesis reaches 95 %.
    reached = p_top >= CONFIDENT
    decided = reached.any(1)
    stop = np.where(decided, reached.argmax(1), budget - 1)
    rows = np.arange(n)
    correct = decided & right[rows, stop]
    size = np.array([str(len(x)) if i < model.n_drift else "hard" for i, x in enumerate(model.hypotheses)])[h]
    kinds = np.array([[t[0] for t in c["tests"]] for c in cases])
    used = np.arange(budget)[None] <= stop[:, None]
    k = int(correct.sum())
    return {
        "n": n,
        "accuracy_by_test": right.mean(0).round(4).tolist(),
        "confident_correct": k / n,
        "confident_correct_ci": wilson(k, n),
        "confident_wrong": float((decided & ~right[rows, stop]).mean()),
        "undecided": float((~decided).mean()),
        "mean_tests": float((stop + 1).mean()),
        "median_tests": float(np.median(stop + 1)),
        "mean_by_kind": {q: float(((kinds == q) & used).sum(1).mean()) for q in ("gain", "phase", "current")} if kinds.size else {},
        "mean_cost": float(cost[rows, stop].mean()),
        "correct_by_fault_count": {str(s): float(correct[size == s].mean()) for s in np.unique(size)},
        "correct_by_hypothesis": [float(correct[h == i].mean()) if (h == i).any() else None
                                  for i in range(len(model.hypotheses))],
        "mean_ms_per_step": float(1e3 * np.mean(np.concatenate([c["seconds"] for c in cases]))),
        "stop_tests": (stop + 1).tolist(),
        "stop_cost": cost[rows, stop].round(3).tolist(),
    }


def paired_difference(a: list, b: list, n_boot: int = 4000, seed: int = 0):
    """Mean of a - b over the same units, with a 95 % bootstrap interval."""
    d = np.asarray(a, float) - np.asarray(b, float)
    idx = np.random.default_rng(seed).integers(len(d), size=(n_boot, len(d)))
    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)
