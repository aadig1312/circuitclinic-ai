"""Challenge rules, service report approval, equipment case and real-circuit comparison."""
import numpy as np
import pytest

from circuitclinic.challenge import LEVELS, judge, new_round, play_ai
from circuitclinic.circuit import RLCCircuit
from circuitclinic.equipment import PROFILE, equipment_investigation, symptom
from circuitclinic.faults import FaultModel, Scenario, generate_scenario
from circuitclinic.investigation import Investigation
from circuitclinic.measurement import Instruments, Test
from circuitclinic.observability import pair_table
from circuitclinic.repair import after_repair, fix_probability, recommended_repair, repaired_scenario, start_verification
from circuitclinic.service import APPROVE, CHECKS, RETURN, approve, service_report_html
from circuitclinic.validation import compare, summary

STARTER, EXPERT = LEVELS


def finish(inv):
    if not inv.log:
        inv.record(inv.simulate(inv.first_test), "opening")
    return play_ai(inv)


# ---- Beat the AI ---------------------------------------------------------
def test_both_sides_get_the_same_unit_readings_and_rules():
    a, b = new_round(5, STARTER, PROFILE.circuit)
    assert a.scenario == b.scenario and a.max_tests == b.max_tests and a.model == b.model
    assert a.log[0]["measurement"] == b.log[0]["measurement"]
    t = Test("current", 1000)
    assert a.simulate(t) == b.simulate(t)
    assert a.posterior is not b.posterior


def test_same_round_number_repeats_the_same_round():
    assert new_round(9, EXPERT, PROFILE.circuit)[0].scenario == new_round(9, EXPERT, PROFILE.circuit)[0].scenario


def test_starter_level_has_exactly_one_faulty_part():
    assert {new_round(s, STARTER, PROFILE.circuit)[0].scenario.h_index for s in range(60)} <= set(LEVELS[STARTER])


def test_scoring_rules():
    human, ai = new_round(3, STARTER, PROFILE.circuit)
    truth = human.scenario.h_index
    play_ai(ai)
    lucky = judge(human, ai, truth)  # one reading, right answer
    assert lucky.winner == ("You" if len(ai.log) > 1 else "Draw")
    assert "not proven" in lucky.human_label or lucky.human_support >= 0.95
    wrong = next(h for h in LEVELS[STARTER] if h != truth)
    assert judge(human, ai, wrong).winner == "AI"
    for f in (500, 900, 1500, 2500, 6000, 9000, 15000):
        human.record(human.simulate(Test("phase", f)))
    assert judge(human, ai, truth).winner == "AI"  # right, but with more tests


def test_ai_finds_most_starter_faults():
    ok = 0
    for s in range(30):
        _, ai = new_round(1000 + s, STARTER, PROFILE.circuit)
        play_ai(ai)
        ok += ai.posterior.probabilities.argmax() == ai.scenario.h_index
    assert ok >= 27


# ---- equipment case ------------------------------------------------------
def test_demo_story():
    """First two best guesses are wrong; one current reading settles it."""
    inv = finish(equipment_investigation())
    lead = [int(e["after"].argmax()) for e in inv.log]
    assert inv.verdict().status == "confirmed" and lead[-1] == inv.scenario.h_index == 5
    assert all(h != 5 for h in lead[:-1])
    assert inv.log[-1]["measurement"].test.kind == "current"
    assert "weaker" in symptom(inv)


@pytest.mark.parametrize("h,word", [(8, "Almost no signal"), (12, "Almost no signal"), (10, "stronger")])
def test_symptom_comes_from_the_reading(h, word):
    inv = equipment_investigation(generate_scenario(4, FaultModel(), h))
    inv.record(inv.simulate(inv.first_test))
    assert word in symptom(inv)


def test_only_available_tools_are_recommended():
    inv = equipment_investigation(kinds=("gain",))
    inv.record(inv.simulate(inv.first_test))
    assert {r.test.kind for r in inv.ranking} == {"gain"}
    assert all(set(q.best_by_kind) == {"gain"} for q in pair_table(inv.posterior, inv.kinds))
    assert finish(inv).verdict().status in ("ambiguous", "budget")


# ---- opens and shorts in repair -----------------------------------------
def test_series_break_needs_both_parts_or_a_continuity_check():
    assert [fix_probability(8, p) for p in (("R",), ("L",), ("R", "L"), ("C",))] == [0.5, 0.5, 1, 0]
    inv = finish(equipment_investigation(generate_scenario(4, FaultModel(), 8)))
    assert recommended_repair(inv.posterior).parts == ("R", "L")
    fixed = np.abs(after_repair(inv.posterior, ("R",), n=2000)[:, 0]) < 0.1
    assert fixed.mean() == pytest.approx(0.5, abs=0.05)


def test_replacing_the_wrong_part_of_a_series_break_is_caught():
    sc = generate_scenario(4, FaultModel(), 8)
    wrong = "L" if sc.open_part == "R" else "R"
    assert repaired_scenario(sc, (sc.open_part,), FaultModel()).truth_name == "Healthy"
    inv = finish(equipment_investigation(sc))
    check = finish(start_verification(inv, (wrong,)))
    assert check.verdict().headline.startswith("Repair incomplete")


@pytest.mark.parametrize("h,part", [(9, "C"), (10, "R"), (11, "L"), (12, "C")])
def test_hard_fault_repair_is_verified(h, part):
    inv = finish(equipment_investigation(generate_scenario(4, FaultModel(), h)))
    assert recommended_repair(inv.posterior).parts == (part,)
    assert finish(start_verification(inv, (part,))).verdict().headline == "Repair verified"


# ---- service report ------------------------------------------------------
def test_report_cannot_be_approved_without_a_person_and_a_passed_check():
    inv = finish(equipment_investigation())
    good = finish(start_verification(inv, ("R", "C")))
    bad = finish(start_verification(inv, ("C",)))
    yes = [True] * len(CHECKS)
    for check, name, ticks in ((None, "Asha", yes), (bad, "Asha", yes), (good, " ", yes), (good, "Asha", [True, True, False])):
        with pytest.raises(ValueError):
            approve(inv, check, name, APPROVE, ticks, "", "now")
    assert approve(inv, bad, "Asha", RETURN, [False] * 3, "R still bad", "now").decision == RETURN
    ap = approve(inv, good, "Asha", APPROVE, yes, "", "27 December 2026")
    eq = {"Equipment": "Demo"}
    assert "DRAFT" not in service_report_html(inv, good, ap, eq, "now")
    assert "does not certify" in service_report_html(inv, good, ap, eq, "now")
    assert "DRAFT" in service_report_html(inv, good, None, eq, "now")
    good.record(good.simulate(Test("gain", 500)))  # any new reading cancels the approval
    assert "DRAFT" in service_report_html(inv, good, ap, eq, "now")


def test_report_text_is_escaped():
    inv = finish(equipment_investigation())
    html = service_report_html(inv, None, None, {"Equipment": "<script>x</script>"}, "now")
    assert "<script>" not in html


# ---- real circuit check --------------------------------------------------
def test_comparison_recovers_a_circuit_solved_independently():
    """Rows are made with node equations, including winding and sense resistors."""
    c, wind, rs = RLCCircuit(), 25.0, 10.0
    rows = []
    for f in (1000, 3000, 5000, 9000):
        s = 2j * np.pi * f
        y1, y2 = 1 / (c.R + wind + s * c.L), s * c.C
        v = np.linalg.solve([[y1 + y2, -y2], [-y2, y2 + 1 / rs]], [2.0 * y1, 0])
        rows.append({"freq": f, "vin": 2.0, "vout": abs(v[0]), "vsense": abs(v[1])})
    out = compare(c, rows, wind, rs)
    assert summary(out)["worst_db"] < 1e-9 and summary(out)["current_mean_abs_db"] < 1e-9
    assert summary(compare(c, rows, 0, rs))["worst_db"] > 0.5  # ignoring the winding is visible


def test_incomplete_rows_are_skipped():
    assert compare(RLCCircuit(), [{"freq": 1000, "vin": None, "vout": 1}, {"freq": 1000, "vin": 1, "vout": float("nan")}]) == []


def test_old_and_new_circuit_give_the_same_physics():
    """Scenario written by hand with a capacitor that lost 40 %."""
    inv = finish(Investigation(PROFILE.circuit, FaultModel(), Instruments(), Scenario(1, 3, (0.0, 0.0, float(np.log(0.6))))))
    assert inv.posterior.probabilities.argmax() == 3
    assert np.exp(np.log(0.6)) == pytest.approx(inv.posterior.component_estimate(3)[2, 0], rel=0.03)
