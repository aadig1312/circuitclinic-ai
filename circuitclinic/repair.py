"""Counterfactual repair planning and post-repair verification.

"What if I replace the capacitor?" is answered with the simulated circuits that
the diagnosis engine still believes in: the chosen parts are swapped for new
ones (random values within tolerance), everything else stays as it is.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .circuit import COMPONENTS
from .faults import FAULTY, HYPOTHESES, N_DRIFT, SERIES_OPEN, FaultModel, Scenario
from .inference import FaultPosterior
from .investigation import Investigation

OPTIONS = tuple(h for h in HYPOTHESES[:N_DRIFT] if h)  # every non-empty set of parts


def fix_probability(h: int, parts) -> float:
    """Chance that replacing `parts` removes every fault if hypothesis h is true.
    For a break in the series path, R and L are equally likely to be the culprit."""
    if h == SERIES_OPEN:
        return len({"R", "L"} & set(parts)) / 2
    return float(set(HYPOTHESES[h]) <= set(parts))


@dataclass(frozen=True)
class RepairOption:
    parts: tuple
    p_fixed: float  # probability that no faulty part remains


def repair_options(post: FaultPosterior) -> list[RepairOption]:
    """Every replacement, with the probability that it removes all faults.
    Ordered by probability (in steps of 1 %), then fewest parts."""
    p = post.probabilities
    opts = []
    for parts in OPTIONS:
        opts.append(RepairOption(parts, float(sum(p[h] * fix_probability(h, parts) for h in range(len(p))))))
    return sorted(opts, key=lambda o: (-round(o.p_fixed, 2), len(o.parts)))


def recommended_repair(post: FaultPosterior, enough: float = 0.95) -> RepairOption:
    """The smallest replacement that is at least `enough` likely to work."""
    good = [o for o in repair_options(post) if o.p_fixed >= enough]
    return min(good, key=lambda o: (len(o.parts), -o.p_fixed))


def after_repair(post: FaultPosterior, parts, n: int = 400, seed: int = 0) -> np.ndarray:
    """Sample the state of the unit after replacing `parts`; log-multipliers (n, 3)."""
    rng = np.random.default_rng([seed, 5])
    hs = rng.choice(len(HYPOTHESES), n, p=post.probabilities)
    theta = np.empty((n, 3))
    for h in np.unique(hs):
        rows = np.flatnonzero(hs == h)
        w = post.weights[h] / post.weights[h].sum()
        theta[rows] = post.theta[h, rng.choice(post.n, len(rows), p=w)]
    fresh = post.model.sample(0, n, rng)
    swap = np.isin(COMPONENTS, parts)
    out = np.where(swap, fresh, theta)
    broken = hs == SERIES_OPEN  # the break sits on the R axis whichever part it is
    fixed = rng.random(n) < fix_probability(SERIES_OPEN, parts)
    out[broken, 0] = np.where(fixed, fresh[:, 0], theta[:, 0])[broken]
    return out


def repaired_scenario(sc: Scenario, parts, model: FaultModel) -> Scenario:
    """The simulated unit after the user really replaces `parts`."""
    seed = sc.seed + 5_000_000
    fresh = model.sample(0, 1, np.random.default_rng([seed, 1]))[0]
    swap = np.isin(COMPONENTS, parts)
    theta = np.where(swap, fresh, np.array(sc.theta))
    if sc.h_index == SERIES_OPEN:
        fixed = sc.open_part in parts
        theta[0] = fresh[0] if fixed else sc.theta[0]
        h = 0 if fixed else SERIES_OPEN
    elif sc.h_index >= N_DRIFT:
        h = 0 if set(HYPOTHESES[sc.h_index]) <= set(parts) else sc.h_index
    else:
        left = FAULTY[sc.h_index] & ~swap
        h = int(np.flatnonzero((FAULTY[:N_DRIFT] == left).all(1))[0])
    return Scenario(seed, h, tuple(map(float, theta)))


def start_verification(inv: Investigation, parts) -> Investigation:
    """A new case on the repaired unit, using fresh readings only.

    Its starting belief is half "the repair did what we predicted" and half the
    ordinary starting belief, so a wrong or badly done repair can be found.
    """
    p = inv.posterior.probabilities
    predicted = np.zeros(len(HYPOTHESES))
    for h, parts_h in enumerate(HYPOTHESES):
        if h < N_DRIFT:
            predicted[HYPOTHESES.index(tuple(c for c in parts_h if c not in parts))] += p[h]
        else:
            fixed = fix_probability(h, parts)
            predicted[0] += p[h] * fixed
            predicted[h] += p[h] * (1 - fixed)
    base = np.array(FaultModel().prior)
    prior = 0.5 * predicted + 0.5 * base
    model = replace(inv.model, prior=tuple(float(x) for x in prior / prior.sum()))
    sc = None if inv.scenario is None else repaired_scenario(inv.scenario, parts, inv.model)
    check = Investigation(inv.circuit, model, inv.instruments, sc, inv.max_tests, inv.kinds)
    check.original, check.replaced = inv, tuple(parts)
    return check
