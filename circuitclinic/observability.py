"""Diagnostic observability map: which faults can be told apart, and with what.

1. `twin_share` answers a structural question, free of noise: if a unit has
   fault A, how often does a unit with fault B exist whose output voltage is
   IDENTICAL at every frequency? H depends only on LC and RC, so the exact twins
   of (R, L, C) are (R/k, L/k, kC). We search all k. Input current has no
   twins, because its magnitude at three frequencies fixes R, L and C.

2. `pair_table` answers a live question: for each pair of explanations still
   open in this case, which remaining test separates them best?
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .faults import HYPOTHESES, N_DRIFT, FaultModel
from .measurement import KINDS, Test, candidate_tests
from .planner import _eig_block

H = len(HYPOTHESES)


def twin_share(model: FaultModel, n: int = 400, seed: int = 0) -> np.ndarray:
    """(8, 8) array for the drift hypotheses: share of units with fault [row] that have a voltage twin with fault [column]."""
    rng = np.random.default_rng(seed)
    span = 2 * np.log(model.max_factor)
    shift = np.linspace(-span, span, 801)[:, None] * np.array([-1.0, -1.0, 1.0])
    out = np.zeros((N_DRIFT, N_DRIFT))
    for a in range(N_DRIFT):
        theta = model.sample(a, n, rng)
        moved = (theta[:, None, :] + shift[None]).reshape(-1, 3)
        dens = model.log_density(np.broadcast_to(moved, (H, *moved.shape)))
        out[a] = np.isfinite(dens).reshape(H, n, -1).any(-1).mean(1)[:N_DRIFT]
    return out


@dataclass(frozen=True)
class PairResult:
    a: int
    b: int
    test: Test
    separation: float  # 0 = this test cannot tell them apart, 1 = settles it
    best_by_kind: dict


def pair_table(post, kinds=KINDS, min_probability: float = 0.02) -> list[PairResult]:
    """Best remaining test for every pair of live explanations, hardest pair first."""
    live = [h for h in range(H) if post.probabilities[h] >= min_probability]
    tests = [t for t in candidate_tests(post.circuit, kinds) if not any(t.same_as(d.test) for d in post.data)]
    rows = []
    for a, b in combinations(live, 2):
        theta, w = post.theta[[a, b]], post.weights[[a, b]]
        score = {}
        for kind in kinds:
            sub = [t for t in tests if t.kind == kind]
            f = np.array([t.freq for t in sub])[:, None, None]
            mean, sd = post.instruments.predict(kind, f, theta[None], post.circuit)
            bits = np.clip(_eig_block(mean, sd, w, np.array([0.5, 0.5])), 0, 1)
            i = int(bits.argmax())
            score[kind] = (float(bits[i]), sub[i])
        value, test = max(score.values(), key=lambda s: s[0])
        rows.append(PairResult(a, b, test, value, {k: s[0] for k, s in score.items()}))
    return sorted(rows, key=lambda r: r.separation)
