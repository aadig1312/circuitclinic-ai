"""Guess or prove: the same broken unit, repaired in two ways.

Guess: take one reading, renew the parts of the likeliest cause, check, and carry on with the
next likeliest cause until the unit works. To be fair, the guesser uses the AI's own beliefs
after that reading, is told the unit is faulty, and its check after each repair is always right.

Prove: CircuitClinic measures until one cause is proven, renews those parts and verifies the
repair with fresh, noisy readings. Its check can be wrong.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .faults import Scenario
from .supply import HYPOTHESES, PARTS, broken_parts, recommended_repair, run_to_end, start_verification, supply_case


@dataclass
class Side:
    rounds: list = field(default_factory=list)  # parts renewed at each attempt
    causes: list = field(default_factory=list)  # what was believed at each attempt
    readings: int = 0
    broken: tuple = ()

    @property
    def renewed(self) -> tuple:
        return tuple(q for q in PARTS if any(q in r for r in self.rounds))

    @property
    def wasted(self) -> tuple:
        return tuple(q for q in self.renewed if q not in self.broken)

    @property
    def fixed(self) -> bool:
        return set(self.broken) <= set(self.renewed)

    @property
    def first_time(self) -> bool:
        return bool(self.rounds) and set(self.broken) <= set(self.rounds[0])


def guess(sc: Scenario, probabilities) -> Side:
    side = Side(readings=1, broken=broken_parts(sc))
    for h in np.argsort(-np.asarray(probabilities)):
        new = tuple(q for q in HYPOTHESES[h] if q not in side.renewed)
        if h == 0 or not new:
            continue
        side.rounds.append(new)
        side.causes.append(int(h))
        if side.fixed:
            break
    return side


def prove(inv) -> Side:
    side = Side(broken=broken_parts(inv.scenario))
    case = inv
    for _ in range(3):
        run_to_end(case)
        side.readings += len(case.log)
        best = int(case.posterior.probabilities.argmax())
        if best == 0:  # the AI says the unit is healthy
            break
        parts = recommended_repair(case.posterior)[0]
        side.rounds.append(parts)
        side.causes.append(best)
        case = start_verification(case, parts)
    return side


def duel(seed: int, h: int | None = None):
    """(hidden unit, guess, prove). Without h, a faulty unit is drawn with the usual starting probabilities."""
    if h is None:
        prior = np.array(supply_case(None).model.prior)
        prior[0] = 0
        h = int(np.random.default_rng([seed, 8]).choice(len(prior), p=prior / prior.sum()))
    inv = supply_case(seed, h)
    inv.record(inv.simulate(inv.first_test), "opening")
    return inv.scenario, guess(inv.scenario, inv.posterior.probabilities), prove(inv)
