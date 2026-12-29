"""Beat the AI: a person and the engine diagnose the same hidden unit.

Fairness rules, all enforced here:
  * same unit, same opening reading, same menu of tests, same test limit;
  * same noise rule: the n-th reading uses the same random draw for both;
  * both know the same things about the case (the level's list of possible faults);
  * the engine never sees the hidden fault. It gets readings only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .circuit import RLCCircuit
from .faults import HYPOTHESES, HYPOTHESIS_NAMES, FaultModel, Scenario, generate_scenario
from .investigation import Investigation
from .measurement import Instruments

LEVELS = {"Starter: exactly one faulty part": (1, 2, 3, 8, 9, 10, 11, 12), "Expert: anything can happen": tuple(range(len(HYPOTHESES)))}
MAX_TESTS = 8


def level_model(level: str) -> FaultModel:
    allowed = LEVELS[level]
    if len(allowed) == len(HYPOTHESES):
        return FaultModel()
    prior = np.full(len(HYPOTHESES), 1e-7)
    prior[list(allowed)] = 1 / len(allowed)
    return FaultModel(prior=tuple(float(x) for x in prior / prior.sum()))


def new_round(seed: int, level: str, circuit: RLCCircuit) -> tuple[Investigation, Investigation]:
    """Returns (human, ai): two independent cases on the same hidden unit."""
    model = level_model(level)
    allowed = LEVELS[level]
    h = int(np.random.default_rng([seed, 7]).choice(allowed)) if len(allowed) < len(HYPOTHESES) else None
    unit: Scenario = generate_scenario(seed, model, h)
    pair = tuple(Investigation(circuit, model, Instruments(), unit, max_tests=MAX_TESTS) for _ in range(2))
    for inv in pair:
        inv.record(inv.simulate(inv.first_test), "opening")
    return pair


def human_menu(circuit: RLCCircuit) -> list[float]:
    """Nine easy-to-read frequencies, all inside the engine's range."""
    return [circuit.f0 * r for r in (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 1.5, 2, 4, 8)]


def play_ai(inv: Investigation) -> Investigation:
    while inv.verdict().status == "open":
        inv.record(inv.simulate(inv.ranking[0].test), "planner")
    return inv


@dataclass(frozen=True)
class Result:
    truth: int
    human_answer: int
    human_correct: bool
    human_tests: int
    human_cost: float
    human_support: float  # what the human's own readings prove about their answer
    ai_answer: int
    ai_correct: bool
    ai_tests: int
    ai_cost: float
    ai_support: float
    winner: str  # "You", "AI", "Draw", "Nobody"

    @property
    def human_label(self) -> str:
        if not self.human_correct:
            return "Wrong"
        return "Correct and proven" if self.human_support >= 0.95 else "Correct, but not proven by the readings"


def judge(human: Investigation, ai: Investigation, answer: int) -> Result:
    """Correct beats wrong. Then fewer tests win, then lower cost."""
    truth = human.scenario.h_index
    p, q = human.posterior.probabilities, ai.posterior.probabilities
    ai_answer = int(q.argmax())
    h_ok, a_ok = answer == truth, ai_answer == truth
    a, b = (len(human.log), human.total_cost), (len(ai.log), ai.total_cost)
    if not h_ok and not a_ok:
        winner = "Nobody"
    elif h_ok != a_ok:
        winner = "You" if h_ok else "AI"
    else:
        winner = "You" if a < b else "AI" if b < a else "Draw"
    return Result(truth, answer, h_ok, len(human.log), human.total_cost, float(p[answer]), ai_answer, a_ok, len(ai.log),
                  ai.total_cost, float(q[ai_answer]), winner)


def answer_name(h: int) -> str:
    return HYPOTHESIS_NAMES[h]


