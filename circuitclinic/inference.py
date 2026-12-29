"""Module 4 - fault investigation engine (Bayesian inference).

For every fault hypothesis h we keep a cloud of simulated circuits (particles)
that represents p(component values | h, data). After each measurement:

  1. every simulated circuit predicts the reading (physics, circuit.py);
  2. the prediction is compared with the observed value (Gaussian noise model);
  3. the evidence p(new reading | h, earlier readings) updates P(h) by Bayes' rule;
  4. the clouds are concentrated on circuits that still agree with ALL readings.

This is a sequential Monte Carlo sampler with adaptive tempering and
Metropolis-Hastings moves, run once per hypothesis. Because evidence is
averaged over each hypothesis's whole range, a compound fault that needs a
coincidence to explain the data is automatically penalised (Bayesian Occam).
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp
from scipy.stats import chi2

from .circuit import RLCCircuit
from .faults import FaultModel
from .measurement import Instruments, Measurement


class FaultPosterior:
    def __init__(self, circuit: RLCCircuit, model: FaultModel, instruments: Instruments,
                 n_particles: int = 1000, seed: int = 0, n_moves: int = 5):
        self.circuit, self.model, self.instruments = circuit, model, instruments
        self.H = len(model.prior)  # number of competing explanations
        self.n, self.n_moves = n_particles, n_moves
        self.rng = np.random.default_rng([seed, 3])
        self.theta = np.stack([model.sample(h, n_particles, self.rng) for h in range(self.H)])
        self.logw = np.full((self.H, n_particles), -np.log(n_particles))
        self.log_evidence = np.zeros(self.H)
        self.data: list[Measurement] = []
        self.increments: list[np.ndarray] = []  # log p(y_t | h, y_<t)
        self.history = [self.probabilities]

    # ----- results -------------------------------------------------------
    @property
    def probabilities(self) -> np.ndarray:
        lp = np.log(self.model.prior) + self.log_evidence
        return np.exp(lp - logsumexp(lp))

    @property
    def entropy_bits(self) -> float:
        p = self.probabilities
        p = p[p > 0]
        return float(-(p * np.log2(p)).sum())

    @property
    def weights(self) -> np.ndarray:
        """Particle weights, normalised to 1 within each hypothesis."""
        return np.exp(self.logw)

    # ----- likelihood ----------------------------------------------------
    def _loglik(self, m: Measurement, theta) -> np.ndarray:
        mean, sd = self.instruments.predict(m.test.kind, m.test.freq, theta, self.circuit)
        return -0.5 * ((m.value - mean) / sd) ** 2 - np.log(sd) - 0.5 * np.log(2 * np.pi)

    # ----- update --------------------------------------------------------
    def update(self, m: Measurement) -> None:
        if not np.isfinite(m.value):
            raise ValueError("The reading must be a finite number")
        phi = np.zeros(self.H)  # how much of the new reading is already absorbed
        inc = np.zeros(self.H)
        active = np.ones(self.H, bool)
        past = list(self.data)
        for _ in range(60):
            ll = self._loglik(m, self.theta)
            # Hypotheses that cannot catch up any more get a cheap estimate only.
            crude = inc + logsumexp(self.logw + (1 - phi)[:, None] * ll, axis=1)
            upper = inc + (1 - phi) * ll.max(1)
            base = np.log(self.model.prior) + self.log_evidence
            hopeless = active & (base + upper < (base + crude).max() - 25)
            inc = np.where(hopeless, crude, inc)
            active &= ~hopeless
            step = np.where(active, self._next_step(ll, 1 - phi), 0.0)
            lw = self.logw + step[:, None] * ll
            total = logsumexp(lw, axis=1)
            inc = inc + np.where(active, total, 0.0)
            self.logw = np.where(active[:, None], lw - total[:, None], self.logw)
            phi = phi + step
            ess = 1 / np.exp(2 * self.logw).sum(1)
            todo = active & (ess < 0.6 * self.n)
            if todo.any():
                self._resample_move(todo, past, m, phi)
            active &= phi < 1 - 1e-12
            if not active.any():
                break
        self.data.append(m)
        self.log_evidence = self.log_evidence + inc
        self.increments.append(inc)
        self.history.append(self.probabilities)

    def _next_step(self, ll, remaining):
        """Largest tempering step per hypothesis that keeps the sample healthy."""
        def ess(s):
            lw = self.logw + s[:, None] * ll
            return np.exp(2 * logsumexp(lw, axis=1) - logsumexp(2 * lw, axis=1))

        target = 0.4 * self.n
        ok = ess(remaining) >= target
        lo, hi = np.zeros(self.H), remaining.copy()
        for _ in range(18):
            mid = (lo + hi) / 2
            good = ess(mid) >= target
            lo, hi = np.where(good, mid, lo), np.where(good, hi, mid)
        return np.where(ok, remaining, np.maximum(lo, 1e-9))

    def _resample_move(self, todo, past, m, phi):
        idx = np.flatnonzero(todo)
        w = np.exp(self.logw[idx])
        cdf = np.cumsum(w, axis=1)
        cdf /= cdf[:, -1:]
        u = (np.arange(self.n) + self.rng.random((len(idx), 1))) / self.n
        for row, h in enumerate(idx):  # systematic resampling
            pick = np.minimum(np.searchsorted(cdf[row], u[row]), self.n - 1)
            self.theta[h] = self.theta[h, pick]
        self.logw[idx] = -np.log(self.n)

        def target(theta):
            lp = self.model.log_density(theta)
            for d in past:
                lp = lp + self._loglik(d, theta)
            return lp + phi[:, None] * self._loglik(m, theta)

        cur = target(self.theta)
        rows = np.arange(self.H)[:, None]
        for _ in range(self.n_moves):
            # Differential-evolution proposal: jumps follow the cloud's own shape,
            # which copes with curved ridges and with separate up/down fault modes.
            a, b = self.rng.integers(self.n, size=(2, self.H, self.n))
            gamma = self.rng.choice([1.0, 0.6, 0.2], size=(self.H, self.n, 1))
            jitter = self.rng.normal(0, 1e-3, self.theta.shape)
            prop = self.theta + gamma * (self.theta[rows, a] - self.theta[rows, b]) + jitter
            new = target(prop)
            accept = todo[:, None] & (np.log(self.rng.random(cur.shape)) < new - cur)
            self.theta = np.where(accept[..., None], prop, self.theta)
            cur = np.where(accept, new, cur)

    # ----- summaries -----------------------------------------------------
    def component_estimate(self, h: int):
        """Median and 90 % interval of the multipliers under hypothesis h; one row per parameter."""
        out = []
        for i in range(self.theta.shape[-1]):
            order = np.argsort(self.theta[h, :, i])
            cdf = np.cumsum(self.weights[h][order])
            pick = np.minimum(np.searchsorted(cdf / cdf[-1], [0.5, 0.05, 0.95]), self.n - 1)
            out.append(np.exp(self.theta[h, order, i][pick]))
        return np.array(out)

    def predict_reading(self, h: int, test):
        """Mean and total spread (model + noise) of a reading under hypothesis h."""
        mean, sd = self.instruments.predict(test.kind, test.freq, self.theta[h], self.circuit)
        w = self.weights[h]
        mu = float((w * mean).sum())
        return mu, float(np.sqrt((w * ((mean - mu) ** 2 + sd**2)).sum()))

    def fit_p_value(self) -> float:
        """Can ANY modelled circuit explain the data? A tiny value means no."""
        if not self.data:
            return 1.0
        live = self.probabilities > 1e-3
        total = 0.0
        for d in self.data:
            mean, sd = self.instruments.predict(d.test.kind, d.test.freq, self.theta[live], self.circuit)
            total = total + ((d.value - mean) / sd) ** 2
        return float(chi2.sf(np.min(total), len(self.data)))
