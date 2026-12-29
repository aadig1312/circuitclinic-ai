"""Two-step test planning.

The one-step planner asks "which test teaches most right now?". This one also
asks "and where would each possible result leave me?". For each of the best
first tests it imagines a spread of readings, updates the belief for each one,
and finds the best second test. A second test is only counted if the first
reading would not already settle the case.

MEASURED RESULT (scripts/run_feature_study.py): choosing tests this way did NOT
beat the one-step planner, and was worse under heavy noise. The app therefore
uses it only to preview what may happen after the recommended test.

    value = expected bits from both tests / expected cost of both tests
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from .inference import FaultPosterior
from .measurement import KINDS, Measurement, Test
from .planner import RankedTest, rank_tests

STOP = 0.95


@dataclass(frozen=True)
class Branch:
    probability: float
    low: float  # range of readings that lead here
    high: float
    leading: int
    p_leading: float
    next_test: Test | None  # None: this reading would settle the case


@dataclass(frozen=True)
class Plan:
    first: RankedTest
    value: float
    p_settled: float  # chance that the first test alone settles the case
    branches: tuple


def _imagine(post: FaultPosterior, m: Measurement) -> FaultPosterior:
    """Belief after an imagined reading, by reweighting only (fast)."""
    new = copy.copy(post)
    lw = post.logw + post._loglik(m, post.theta)
    top = lw.max(1, keepdims=True)
    inc = top[:, 0] + np.log(np.exp(lw - top).sum(1))
    new.logw = lw - inc[:, None]
    new.log_evidence = post.log_evidence + inc
    new.data = [*post.data, m]
    return new


def _possible_readings(post, test, n):
    """n equally likely readings (quantiles of the predictive distribution)."""
    mean, sd = post.instruments.predict(test.kind, test.freq, post.theta, post.circuit)
    w = (post.probabilities[:, None] * post.weights).ravel()
    order = np.argsort(mean.ravel())
    cdf = np.cumsum(w[order])
    pick = np.minimum(np.searchsorted(cdf / cdf[-1], (np.arange(n) + 0.5) / n), len(order) - 1)
    rng = np.random.default_rng(0)
    return np.sort(mean.ravel()[order][pick] + sd.ravel()[order][pick] * rng.standard_normal(n))


def plan(post: FaultPosterior, kinds=KINDS, ranking=None, width: int = 6, outcomes: int = 10) -> list[Plan]:
    ranking = ranking or rank_tests(post, kinds)
    plans = []
    for first in ranking[:width]:
        readings = _possible_readings(post, first.test, outcomes)
        bits2 = cost2 = settled = 0.0
        branches = []
        for y in readings:
            then = _imagine(post, Measurement(first.test, float(y)))
            p = then.probabilities
            second = None
            if p.max() >= STOP:
                settled += 1 / outcomes
            else:
                best = rank_tests(then, kinds)[0]
                bits2 += best.eig / outcomes
                cost2 += best.cost / outcomes
                second = best.test
            branches.append(Branch(1 / outcomes, float(y), float(y), int(p.argmax()), float(p.max()), second))
        plans.append(Plan(first, (first.eig + bits2) / (first.cost + cost2), settled, tuple(_merge(branches))))
    return sorted(plans, key=lambda q: -q.value)


def _merge(branches):
    """Join neighbouring readings that lead to the same kind of next step."""
    out = []
    for b in branches:
        a = out[-1] if out else None
        key = lambda x: (x.leading if x.next_test is None else None, x.next_test.kind if x.next_test else None)  # noqa: E731
        if a and key(a) == key(b):
            out[-1] = Branch(a.probability + b.probability, a.low, b.high,
                             *((a.leading, a.p_leading, a.next_test) if a.p_leading >= b.p_leading else (b.leading, b.p_leading, b.next_test)))
        else:
            out.append(b)
    return out
