"""Drive the real Streamlit app without a browser."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
PAGES = ["overview", "results", "tour", "power_supply", "challenge", "investigate", "tools", "lab", "real_circuit", "benchmark", "method"]


def page(name):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    if name != "overview":
        at.switch_page(f"views/{name}.py").run()
    assert not at.exception
    return at


def click(at, label):
    next(b for b in at.button if b.label == label).click().run()
    assert not at.exception, at.exception
    return at


def has(at, label):
    return any(b.label == label for b in at.button)


def solve(at):
    while has(at, "Take this measurement"):
        click(at, "Take this measurement")
    return at


@pytest.mark.parametrize("name", PAGES)
def test_every_page_loads(name):
    page(name)


def test_guided_demo_runs_to_the_end():
    at = page("tour")
    seen = []
    while has(at, "Next"):
        click(at, "Next")
        seen += [s.value for s in at.success]
    assert any("Proven: faulty resistor and capacitor" in s for s in seen)
    assert any("Repair verified" in s for s in seen)
    assert has(at, "Beat the AI")


def test_demo_case_reaches_the_right_answer_and_hides_the_truth():
    at = click(page("investigate"), "Start demo case")
    while has(at, "Take this measurement"):
        assert not any("Truth:" in s.value for s in [*at.success, *at.warning])
        click(at, "Take this measurement")
    assert any("Confirmed: R + C faults" in s.value for s in at.success)
    click(at, "Reveal the hidden fault")
    assert any("Truth: R + C faults" in s.value for s in at.success)


def test_typed_readings_give_a_diagnosis():
    at = page("investigate")
    next(r for r in at.radio if r.key == "mode").set_value("manual").run()
    click(at, "Start investigation")
    # Healthy 4.7 ohm / 470 uH / 4.7 uF filter: the gain at resonance is Q = 2.13.
    next(n for n in at.number_input if n.label.startswith("Output voltage")).set_value(2.13).run()
    click(at, "Add this reading")
    assert len(at.session_state.inv.log) == 1
    assert at.session_state.inv.posterior.probabilities.argmax() == 0


def test_a_dead_output_can_be_typed_as_zero():
    at = page("investigate")
    next(r for r in at.radio if r.key == "mode").set_value("manual").run()
    click(at, "Start investigation")
    next(n for n in at.number_input if n.label.startswith("Output voltage")).set_value(0.0).run()
    click(at, "Add this reading")
    p = at.session_state.inv.posterior.probabilities
    assert p[8] + p[12] > 0.95  # broken series path or shorted capacitor


def sign(at, name="A. Technician", ticks=True):
    next(t for t in at.text_input if t.label == "Technician's name").set_value(name)
    next(s for s in at.selectbox if s.label == "Decision").set_value("Repair accepted")
    for i in range(3):
        next(c for c in at.checkbox if c.key == f"chk{i}").set_value(ticks)
    return click(at, "Sign the report")


def test_repair_is_verified_and_only_then_can_be_signed():
    at = solve(click(page("investigate"), "Start demo case"))
    sign(at)
    assert any("has not passed" in e.value for e in at.error)
    assert at.session_state.approval is None
    solve(click(at, "Fit the new parts and check the repair"))
    assert any("Repair verified" in s.value for s in at.success)
    sign(at, ticks=False)
    assert any("Confirm every statement" in e.value for e in at.error)
    sign(at)
    assert at.session_state.approval.technician == "A. Technician"
    click(at, "Back to the original case")
    assert at.session_state.inv.original is None
    assert any("signed by A. Technician" in s.value for s in at.success)


def test_beat_the_ai_round():
    at = click(page("challenge"), "Start")
    assert not any("real fault" in s.value for s in [*at.success, *at.info])
    click(at, "Take this reading") if has(at, "Take this reading") else None
    box = next(s for s in at.selectbox if s.label == "What is wrong with this unit?")
    box.set_value(at.session_state.game["pair"][0].scenario.h_index).run()
    click(at, "Submit answer")
    res = at.session_state.game["result"]
    assert res.human_correct and len(at.session_state.board) == 1
    click(at, "Next round")
    assert at.session_state.game["result"] is None


def test_tools_page_shows_blind_spots():
    at = page("tools")
    assert any("Blind spots" in w.value for w in at.warning)
    next(c for c in at.checkbox if c.label.startswith("Current")).check().run()
    assert any("No blind spots" in s.value for s in at.success)
