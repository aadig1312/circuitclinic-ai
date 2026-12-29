"""Observability map, repair planning, verification and look-ahead."""
import numpy as np
import pytest

from circuitclinic.circuit import RLCCircuit, transfer_function
from circuitclinic.faults import HYPOTHESES, FaultModel, Scenario, generate_scenario
from circuitclinic.inference import FaultPosterior
from circuitclinic.equipment import equipment_investigation as demo_investigation
from circuitclinic.investigation import Investigation
from circuitclinic.lookahead import plan
from circuitclinic.measurement import Instruments, Measurement, Test
from circuitclinic.observability import pair_table, twin_share
from circuitclinic.repair import after_repair, recommended_repair, repair_options, repaired_scenario, start_verification

C, M, I = RLCCircuit(), FaultModel(), Instruments()


def finish(inv):
    test = inv.first_test
    while True:
        inv.record(inv.simulate(test))
        if inv.verdict().status != "open":
            return inv
        test = inv.ranking[0].test


def test_twin_map_matches_hand_analysis():
    t = twin_share(M)
    np.testing.assert_allclose(np.diag(t), 1)
    # A healthy unit scaled along the twin line has R and L off together and C the other way: only R+L+C.
    assert t[0, 1] == t[0, 2] == t[0, 3] == 0
    assert t[0, 7] > 0.9
    # Compound pairs hide behind each other for many units.
    assert t[4, 5] > 0.2 and t[4, 6] > 0.2


def test_twins_really_have_the_same_voltage_curve():
    f = C.f0 * np.logspace(-1, 1, 40)
    a, b = C.scaled((1.4, 0.65, 1)), C.scaled((1.4 / 0.65, 1, 0.65))
    np.testing.assert_allclose(transfer_function(f, *a.values), transfer_function(f, *b.values), rtol=1e-12)


def test_current_magnitude_at_three_frequencies_fixes_all_parts():
    """|Z|^2 = (R^2 - 2L/C) + L^2 w^2 + 1/(C^2 w^2) is linear in three unknowns."""
    w = 2 * np.pi * C.f0 * np.array([0.5, 1.0, 2.0])
    z2 = np.abs(C.R + 1j * (w * C.L - 1 / (w * C.C))) ** 2
    a, l2, ic2 = np.linalg.solve(np.c_[np.ones(3), w**2, w**-2], z2)
    L, cap = np.sqrt(l2), 1 / np.sqrt(ic2)
    np.testing.assert_allclose([np.sqrt(a + 2 * L / cap), L, cap], C.values, rtol=1e-6)


def test_pair_table_says_current_separates_the_demo_rivals():
    inv = demo_investigation()
    inv.record(inv.simulate(inv.first_test))
    inv.record(inv.simulate(inv.ranking[0].test))
    row = next(r for r in pair_table(inv.posterior) if {r.a, r.b} == {4, 5})
    assert row.test.kind == "current" and row.separation > 0.9
    assert row.best_by_kind["gain"] < 0.2


def test_repair_probabilities_add_up():
    inv = finish(demo_investigation())
    by = {o.parts: o.p_fixed for o in repair_options(inv.posterior)}
    p = inv.posterior.probabilities
    assert by[("R", "L", "C")] == pytest.approx(1)
    assert by[("C",)] == pytest.approx(p[0] + p[3])
    assert recommended_repair(inv.posterior).parts == ("R", "C")


def test_counterfactual_replaces_only_the_chosen_parts():
    inv = finish(demo_investigation())
    theta = after_repair(inv.posterior, ("C",))
    assert (np.abs(theta[:, 2]) <= np.log(1.05) + 1e-9).all()  # new part, within tolerance
    assert np.exp(np.median(theta[:, 0])) == pytest.approx(inv.scenario.multipliers[0], rel=0.03)  # R still drifted


def test_repaired_scenario_tracks_what_is_left():
    sc = generate_scenario(5, M, 7)
    assert repaired_scenario(sc, ("R",), M).truth_name == "L + C faults"
    assert repaired_scenario(sc, ("R", "L", "C"), M).truth_name == "Healthy"


@pytest.mark.parametrize("parts,expected", [(("R", "C"), "Repair verified"), (("C",), "Repair incomplete, R fault")])
def test_verification_accepts_good_and_rejects_partial_repair(parts, expected):
    sc = Scenario(77, 5, (float(np.log(1.6)), 0.0, float(np.log(0.6))))
    inv = finish(Investigation(C, M, I, sc))
    check = finish(start_verification(inv, parts))
    assert check.verdict().headline == expected
    assert len(check.log) >= 2


def test_lookahead_plan_is_valid():
    post = FaultPosterior(C, M, I)
    post.update(Measurement(Test("gain", C.f0), 3.55))
    before = post.probabilities.copy()
    plans = plan(post)
    np.testing.assert_array_equal(before, post.probabilities)  # imagining changes nothing
    assert all(a.value >= b.value for a, b in zip(plans, plans[1:]))
    for q in plans:
        assert sum(b.probability for b in q.branches) == pytest.approx(1)
        assert 0 <= q.p_settled <= 1
    assert len(HYPOTHESES) == 13
