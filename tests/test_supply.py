"""Medical power-supply model: physics, statistics, diagnosis, repair and page."""
import subprocess

import numpy as np
import pytest

from circuitclinic import spice
from circuitclinic.benchmark import run_case
from circuitclinic.blind_bench import BlindBench
from circuitclinic.faults import Scenario, generate_scenario
from circuitclinic.investigation import Investigation
from circuitclinic.measurement import Instruments, Test
from circuitclinic.supply import (BAD, CAP_SHORT, DESIGN, FIELD_SIGMA, GOOD, HYPOTHESES, NARROW, N_DRIFT, NAMES, SERIES_OPEN, SupplyFilter, SupplyModel, fix_probability, part_rows,
                                  recommended_repair, repaired_unit, run_to_end, start_verification, supply_case)
from tests.test_app import click, page

F = np.logspace(1.5, 5, 40)
STATES = [np.zeros(4), np.log([5, 0.5, 0.5, 6]), SupplyModel().sample(CAP_SHORT, 1, np.random.default_rng(0))[0],
          SupplyModel().sample(SERIES_OPEN, 1, np.random.default_rng(0))[0]]


@pytest.mark.parametrize("theta", STATES)
def test_response_matches_a_nodal_solver(theta):
    rs, l, c, esr = DESIGN.values * np.exp(theta)
    h, y = DESIGN.respond(F, np.asarray(theta))
    for k, f in enumerate(F):
        w = 2 * np.pi * f
        ys, yc = 1 / (rs + 1j * w * l), 1j * w * c
        # Unknown node voltages: output, and the point between C and its ESR.
        a = np.array([[ys + yc + 1 / DESIGN.Rload, -yc], [-yc, yc + 1 / esr]])
        out = np.linalg.solve(a, np.array([ys, 0]))[0]
        assert abs(h[k] - out) < 1e-6 * max(abs(out), 1e-9)
        assert abs(y[k] - (1 - out) * ys) < 1e-6 * abs(ys)


@pytest.mark.skipif(not spice.available(), reason="ngspice not installed")
@pytest.mark.parametrize("theta", STATES[:3])
def test_response_matches_ngspice(theta, tmp_path):
    rs, l, c, esr = DESIGN.values * np.exp(theta)
    (tmp_path / "s.cir").write_text(f"""* supply filter
V1 in 0 DC 0 AC 1
R1 in a {rs:.12g}
L1 a out {l:.12g}
C1 out x {c:.12g}
R2 x 0 {esr:.12g}
R3 out 0 {DESIGN.Rload}
.control
set wr_singlescale
set numdgt=12
ac dec 10 50 50000
wrdata o.txt v(out) i(V1)
quit
.endc
.end
""")
    subprocess.run(["ngspice", "-b", "s.cir"], cwd=tmp_path, capture_output=True, timeout=60, check=False)
    a = np.loadtxt(tmp_path / "o.txt")
    h, y = DESIGN.respond(a[:, 0], np.asarray(theta))
    assert np.allclose(h, a[:, 1] + 1j * a[:, 2], rtol=1e-6)
    assert np.allclose(y, -(a[:, 3] + 1j * a[:, 4]), rtol=1e-6)


def test_ageing_raises_esr_and_never_raises_capacitance():
    x = SupplyModel().sample(3, 2000, np.random.default_rng(1))
    assert (x[:, 2] <= 1e-9).all() and (np.exp(x[:, 3]) >= 1.3 - 1e-9).all()
    assert (abs(x[:, 0]) <= np.log(1.2)).all() and (abs(x[:, 1]) <= np.log(1.1)).all()


def test_wide_ranges_contain_the_old_ones_and_start_at_the_healthy_limit():
    assert (BAD[:, 0] <= NARROW[:, 0]).all() and (BAD[:, 1] >= NARROW[:, 1]).all()
    assert np.isclose(BAD[0, 0], GOOD[0]) and np.isclose(BAD[3, 0], GOOD[3])


def test_extreme_capacitor_fault_is_named_where_the_old_ranges_failed():
    theta = (0.0, 0.0, float(np.log(0.2)), float(np.log(15)))
    unit = Scenario(77, 3, theta, NAMES)
    inv = Investigation(DESIGN, SupplyModel(), Instruments(), unit)
    assert run_to_end(inv).posterior.probabilities.argmax() == 3


def test_typed_readings_use_field_mode():
    assert supply_case(None).instruments.sigma == FIELD_SIGMA and supply_case(1).instruments.sigma == Instruments().sigma


@pytest.mark.skipif(not spice.available(), reason="ngspice not installed")
def test_blind_bench_is_close_to_the_model_but_not_equal():
    quiet = BlindBench(sigma=dict.fromkeys(("gain", "phase", "current"), 1e-9))
    rng = np.random.default_rng(0)
    diff = [quiet.measure(Test("gain", f), np.zeros(4), DESIGN, rng).value - float(Instruments().predict("gain", f, np.zeros(4), DESIGN)[0]) for f in (200, 1591, 8000)]
    assert 0.01 < max(map(abs, diff)) < 2


def test_samples_have_positive_density_only_under_a_matching_cause():
    m, rng = SupplyModel(), np.random.default_rng(2)
    theta = np.stack([m.sample(h, 300, rng) for h in range(len(HYPOTHESES))])
    assert np.isfinite(m.log_density(theta)).all()
    healthy = np.broadcast_to(theta[0], theta.shape)
    d = m.log_density(healthy)
    assert np.isfinite(d[0]).all() and np.isneginf(d[1:]).all()


def test_probabilities_match_brute_force():
    inv = supply_case(22)
    for _ in range(2):
        inv.record(inv.simulate(inv.ranking[0].test if inv.log else inv.first_test))
    m, rng, n = SupplyModel(), np.random.default_rng(3), 400_000
    ev = []
    for h in range(len(HYPOTHESES)):
        th, ll = m.sample(h, n, rng), 0
        for d in inv.posterior.data:
            mean, sd = inv.instruments.predict(d.test.kind, d.test.freq, th, DESIGN)
            ll = ll - 0.5 * ((d.value - mean) / sd) ** 2 - np.log(sd)
        ev.append(np.exp(ll).mean())
    exact = np.array(ev) * m.prior
    assert np.abs(inv.posterior.probabilities - exact / exact.sum()).max() < 0.06


@pytest.mark.parametrize("h", range(len(HYPOTHESES)))
def test_every_cause_can_be_found(h):
    got = [run_to_end(supply_case(4000 + 10 * h + i, h)).posterior.probabilities.argmax() for i in range(3)]
    assert got.count(h) >= 2


def test_repair_is_verified_and_incomplete_repair_is_caught():
    inv = run_to_end(supply_case())
    assert inv.verdict().headline == "Bad joint + aged capacitor"
    parts, p = recommended_repair(inv.posterior)
    assert set(parts) == {"joint", "capacitor"} and p >= 0.95
    assert run_to_end(start_verification(inv, parts)).verdict().headline == "Repair verified"
    bad = run_to_end(start_verification(inv, ("capacitor",)))
    assert bad.scenario.truth_name == "Bad joint" and bad.verdict().headline == "Repair incomplete, Bad joint"


def test_repair_changes_only_the_renewed_part():
    m = SupplyModel()
    sc = generate_scenario(5, m, N_DRIFT - 1)
    new = repaired_unit(sc, ("choke",), m)
    assert new.truth_name == "Bad joint + aged capacitor" and new.theta[1] != sc.theta[1]
    assert [new.theta[i] for i in (0, 2, 3)] == [sc.theta[i] for i in (0, 2, 3)]
    assert fix_probability(SERIES_OPEN, ("joint",)) == 0.5


def test_bad_values_are_rejected_and_rows_are_complete():
    with pytest.raises(ValueError):
        SupplyFilter(ESR=0)
    with pytest.raises(ValueError):
        SupplyModel(prior=(1.0,))
    inv = supply_case(9)
    inv.record(inv.simulate(inv.first_test))
    assert all(len(part_rows(inv, h)) == 4 for h in range(len(NAMES)))


def test_adaptive_beats_the_fixed_sweep_on_average():
    n = {s: np.mean([next(i for i, p in enumerate([*c["p_top"], 1]) if p >= 0.95) + 1 for h in range(12) for k in range(2)
                     for c in [run_case(s, 7000 + 10 * h + k, h, DESIGN, SupplyModel(), stop=True)]]) for s in ("adaptive", "fixed")}
    assert n["adaptive"] < n["fixed"]


def test_page_runs_the_whole_workflow():
    at = page("power_supply")
    click(at, "Teaching case")
    assert not any("Hidden truth" in x.value for x in [*at.success, *at.warning])
    click(at, "Take this reading")
    click(at, "Let the AI finish")
    assert any("Proven: Bad joint + aged capacitor" in s.value for s in at.success)
    click(at, "Do this repair and check it")
    click(at, "Let the AI finish")
    assert any("Repair verified" in s.value for s in at.success)
    click(at, "Back to the original case")
    click(at, "Reveal the hidden truth")
    assert any("The AI was right" in s.value for s in at.success)


def test_page_accepts_typed_readings():
    at = click(page("power_supply"), "My own readings")
    next(n for n in at.number_input if n.label.startswith("Output voltage")).set_value(3.08).run()
    click(at, "Add this reading")
    # 3.08 is close to the healthy peak of 3.17, so "healthy" must lead.
    assert len(at.session_state.psu.log) == 1 and at.session_state.psu.posterior.probabilities.argmax() == 0


def test_a_mistyped_reading_can_be_undone():
    at = click(page("power_supply"), "My own readings")
    assert any("A healthy supply reads about" in m.value and "output ÷ input" in m.value for m in at.markdown)
    for value, n in ((0.97, 1), (900.0, 2)):
        next(x for x in at.number_input if x.label.startswith(("Output voltage", "Input current"))).set_value(value).run()
        click(at, "Add this reading")
        assert len(at.session_state.psu.log) == n
    assert at.session_state.psu.verdict().status == "misfit"
    click(at, "Undo the last reading")
    assert len(at.session_state.psu.log) == 1 and at.session_state.psu.verdict().status == "open"
