"""Round 3: own circuits, guess against proof, and the job card."""
import dataclasses

import numpy as np
import pytest

from circuitclinic.duel import Side, duel, guess
from circuitclinic.faults import Scenario
from circuitclinic.jobcard import job_card
from circuitclinic.supply import (DESIGN, DESIGN_LIMITS, HYPOTHESES, NAMES, SERIES_OPEN, SupplyFilter, broken_parts, check_design, random_design, repaired_unit, run_to_end, start_verification,
                                  supply_case, SupplyModel)
from tests.test_app import click, page

OTHER = SupplyFilter(0.05, 470e-6, 1000e-6, 0.05, 22.0)


def test_random_designs_stay_inside_the_tested_limits():
    for s in range(20):
        c = random_design(np.random.default_rng(s))
        assert check_design(c) is None and all(lo <= getattr(c, k) <= hi for k, (lo, hi) in DESIGN_LIMITS.items())
    assert check_design(DESIGN) is None


@pytest.mark.parametrize("change", [{"Rs": 1.0, "ESR": 1.0, "L": 10e-6}, {"Rload": 5.0, "L": 10e-3, "C": 10e-6}, {"L": 10e-3, "C": 4700e-6, "Rs": 0.01, "ESR": 0.01}])
def test_unsuitable_designs_are_explained(change):
    assert check_design(dataclasses.replace(DESIGN, **change))


def test_another_circuit_is_diagnosed_repaired_and_verified():
    inv = run_to_end(supply_case(31, 3, circuit=OTHER))
    assert inv.circuit == OTHER and inv.posterior.probabilities.argmax() == 3
    check = run_to_end(start_verification(inv, ("capacitor",)))
    assert check.circuit == OTHER and check.verdict().headline == "Repair verified"


def test_scores_are_counted_correctly():
    s = Side(rounds=[("choke",), ("joint",)], broken=("joint",))
    assert s.renewed == ("joint", "choke") and s.wasted == ("choke",) and s.fixed and not s.first_time
    assert not Side(broken=("joint",)).fixed


def test_guesser_follows_the_likeliest_cause_until_the_unit_works():
    unit = Scenario(1, 5, (0.0,) * 4, NAMES)  # bad joint + aged capacitor
    p = np.zeros(12)
    p[[0, 2, 3, 1]] = 0.5, 0.3, 0.15, 0.05  # "healthy" is never repaired
    g = guess(unit, p)
    assert g.rounds == [("choke",), ("capacitor",), ("joint",)] and g.wasted == ("choke",) and g.fixed


def test_hidden_series_break_matches_the_repair_simulation():
    for seed in range(8):
        sc = Scenario(seed, SERIES_OPEN, tuple(SupplyModel().sample(SERIES_OPEN, 1, np.random.default_rng(seed))[0]), NAMES)
        part = broken_parts(sc)
        assert repaired_unit(sc, part, SupplyModel()).h_index == 0
        other = tuple({"joint", "choke"} - set(part))
        assert repaired_unit(sc, other, SupplyModel()).h_index == SERIES_OPEN


def test_both_sides_get_the_same_unit_and_the_result_repeats():
    a, b = duel(4), duel(4)
    assert a[0] == b[0] and a[1] == b[1] and a[2] == b[2]
    assert a[1].broken == a[2].broken == HYPOTHESES[a[0].h_index]
    assert not a[1].first_time and a[2].first_time and a[2].wasted == ()


def test_job_card_holds_the_cause_every_reading_and_the_check():
    inv = run_to_end(supply_case())
    card = job_card(inv)
    assert "Cause: Bad joint + aged capacitor" in card and card.count("<tr>") == 1 + len(inv.log) + 1 + 4 and "Repair done" not in card
    check = run_to_end(start_verification(inv, ("joint", "capacitor")))
    assert "Check after the repair: Repair verified" in job_card(check) and "does not certify" in card


def test_duel_page():
    at = page("duel")
    click(at, "Break a power supply")
    assert any("Bad joint + aged capacitor" in m.value for m in at.markdown)
    click(at, "Break another one")
    assert len(at.session_state.duels) == 2
    click(at, "Start over")
    assert not at.session_state.duels


def test_own_circuit_page():
    at = click(page("power_supply"), "My own circuit")
    next(n for n in at.number_input if n.label.startswith("Choke (")).set_value(470.0).run()
    click(at, "Hide a fault in it")
    assert np.isclose(at.session_state.psu.circuit.L, 470e-6) and len(at.session_state.psu.log) == 1
    click(at, "Let the AI finish")
    assert any("Your circuit" in m.value for m in at.markdown)
