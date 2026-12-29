"""Module 3 - adaptive diagnostic planner.

For each candidate test d the planner computes the expected information gain
about WHICH fault is present:

    EIG(d) = H[ p(y | d) ] - sum_h P(h) H[ p(y | h, d) ]      (bits)

This is the mutual information between the fault hypothesis and the future
reading y: how much we expect to learn, averaged over all readings we might see.
p(y | h, d) comes from the simulated circuits held by the inference engine, plus
measurement noise. The chosen test maximises EIG per unit cost.

Repeated tests get a low EIG automatically, because the clouds already agree on
their outcome. In addition, exact repeats are removed from the menu.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .inference import FaultPosterior
from .measurement import KINDS, Test, candidate_tests

BINS = 1024


@dataclass(frozen=True)
class RankedTest:
    test: Test
    eig: float  # bits
    cost: float

    @property
    def score(self) -> float:
        return self.eig / self.cost


def expected_information_gain(post: FaultPosterior, tests) -> np.ndarray:
    """EIG in bits for each test, by numerical integration over the reading."""
    p = post.probabilities
    live = np.flatnonzero(p > 1e-4)
    ph = p[live] / p[live].sum()
    if len(live) < 2:
        return np.zeros(len(tests))
    theta, w = post.theta[live], post.weights[live]
    out = np.zeros(len(tests))
    for kind in KINDS:
        idx = [i for i, t in enumerate(tests) if t.kind == kind]
        if not idx:
            continue
        freqs = np.array([tests[i].freq for i in idx])[:, None, None]
        mean, sd = post.instruments.predict(kind, freqs, theta[None], post.circuit)  # (d, h, n)
        out[idx] = _eig_block(mean, sd, w, ph)
    return np.maximum(out, 0.0)


def _eig_block(mean, sd, w, ph):
    D, L, N = mean.shape
    sigma = np.sqrt(np.einsum("dhn,hn,h->d", sd**2, w, ph))
    lo = mean.min((1, 2)) - 5 * sigma
    span = mean.max((1, 2)) + 5 * sigma - lo
    width = span / BINS
    pos = (mean - lo[:, None, None]) / width[:, None, None] - 0.5
    left = np.clip(np.floor(pos).astype(int), 0, BINS - 2)
    frac = pos - left
    offset = (np.arange(D)[:, None, None] * L + np.arange(L)[None, :, None]) * BINS
    ww = np.broadcast_to(w, mean.shape)
    hist = np.bincount((offset + left).ravel(), (ww * (1 - frac)).ravel(), D * L * BINS)
    hist += np.bincount((offset + left + 1).ravel(), (ww * frac).ravel(), D * L * BINS)
    hist = hist.reshape(D, L, BINS)
    # Blur with the measurement noise (Gaussian) in the Fourier domain. The blur
    # is at least one bin wide so that a finite cloud does not look informative.
    s = np.maximum(sigma / width, 1.0)
    k = 2 * np.pi * np.fft.rfftfreq(BINS)
    dens = np.fft.irfft(np.fft.rfft(hist, axis=-1) * np.exp(-0.5 * (k * s[:, None, None]) ** 2), BINS, axis=-1)
    dens = np.maximum(dens, 1e-300)
    dens /= dens.sum(-1, keepdims=True)

    def entropy(q):
        return -(q * np.log2(np.maximum(q, 1e-300))).sum(-1)

    mix = np.einsum("dhb,h->db", dens, ph)
    return entropy(mix) - np.einsum("dh,h->d", entropy(dens), ph)


def rank_tests(post: FaultPosterior, kinds=KINDS, tests=None) -> list[RankedTest]:
    """All not-yet-done candidate tests, best first."""
    tests = tests if tests is not None else candidate_tests(post.circuit, kinds)
    tests = [t for t in tests if not any(t.same_as(d.test) for d in post.data)]
    eig = expected_information_gain(post, tests)
    ranked = [RankedTest(t, float(e), post.instruments.cost[t.kind]) for t, e in zip(tests, eig)]
    return sorted(ranked, key=lambda r: -r.score)
