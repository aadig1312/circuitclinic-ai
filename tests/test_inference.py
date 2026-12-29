"""Diagnosis engine: checked against brute-force integration, not against itself."""
import numpy as np
import pytest

from circuitclinic.circuit import RLCCircuit, transfer_function
from circuitclinic.faults import FaultModel, generate_scenario, noise_rng
from circuitclinic.inference import FaultPosterior
from circuitclinic.investigation import Investigation
from circuitclinic.measurement import Instruments, Measurement, Test
from circuitclinic.planner import candidate_tests

C, M, I = RLCCircuit(), FaultModel(), Instruments()


def readings(scenario, tests):
    return [I.measure(t, scenario.theta, C, noise_rng(scenario.seed, k)) for k, t in enumerate(tests)]


@pytest.mark.parametrize("h,seed", [(1, 5), (3, 11), (5, 13), (0, 2), (9, 4), (11, 6)])
def test_probabilities_match_brute_force_monte_carlo(h, seed):
    """Reference: P(h | data) from 2 million plain prior samples per hypothesis."""
    sc = generate_scenario(seed, M, h)
    data = readings(sc, [Test("gain", C.f0), Test("gain", 1.6 * C.f0)])
    rng = np.random.default_rng(99)
    ev = np.zeros(13)
    for k in range(13):
        theta = M.sample(k, 2_000_000, rng)
        ll = 0.0
        for d in data:
            mu, sd = I.predict(d.test.kind, d.test.freq, theta, C)
            ll = ll - 0.5 * ((d.value - mu) / sd) ** 2 - np.log(sd)
        ev[k] = np.exp(ll).mean()
    ref = ev * M.prior / (ev * M.prior).sum()
    est = np.mean([_posterior(data, s).probabilities for s in range(6)], axis=0)
    np.testing.assert_allclose(est, ref, atol=0.05)


def _posterior(data, seed=0):
    p = FaultPosterior(C, M, I, seed=seed)
    for d in data:
        p.update(d)
    return p


def test_voltage_ratio_alone_cannot_identify_components():
    """Structural fact: H depends only on LC and RC, so (R, L, C) and
    (R/k, L/k, kC) give exactly the same voltage response."""
    f = C.f0 * np.logspace(-1, 1, 50)
    for k in (0.5, 1.5, 2.0):
        a = transfer_function(f, C.R, C.L, C.C)
        b = transfer_function(f, C.R / k, C.L / k, C.C * k)
        np.testing.assert_allclose(a, b, rtol=1e-12)


def _compound():
    from circuitclinic.faults import Scenario
    # R +40 %, L -35 %. The same voltage response is produced by R x2.15 with C x0.65,
    # and by L x0.46 with C x1.40, both of which lie inside the modelled fault range.
    return Scenario(1, 4, (float(np.log(1.4)), float(np.log(0.65)), 0.0))


def test_engine_reports_ambiguity_when_only_voltage_is_measured():
    inv = Investigation(C, M, I, _compound(), kinds=("gain", "phase"), max_tests=8)
    inv.record(inv.simulate(inv.first_test))
    while inv.verdict().status == "open":
        inv.record(inv.simulate(inv.ranking[0].test))
    assert inv.verdict().status in ("ambiguous", "budget")
    assert inv.posterior.probabilities.max() < 0.95
    assert (inv.posterior.probabilities[4:7] > 0.05).sum() >= 2


def test_one_current_reading_resolves_that_ambiguity():
    inv = Investigation(C, M, I, _compound())
    inv.record(inv.simulate(inv.first_test))
    while inv.verdict().status == "open":
        inv.record(inv.simulate(inv.ranking[0].test))
    assert inv.verdict().status == "confirmed"
    assert inv.posterior.probabilities.argmax() == 4
    assert any(e["measurement"].test.kind == "current" for e in inv.log)


@pytest.mark.parametrize("h", range(8))
def test_estimates_cover_the_true_values(h):
    sc = generate_scenario(400 + h, M, h)
    tests = [Test("gain", C.f0), Test("current", 0.5 * C.f0), Test("gain", 1.5 * C.f0), Test("phase", 0.8 * C.f0)]
    p = _posterior(readings(sc, tests))
    assert p.probabilities.argmax() == h
    est = p.component_estimate(h)
    np.testing.assert_allclose(est[:, 0], sc.multipliers, rtol=0.08)


def test_probabilities_are_calibrated():
    """When the engine says 70-99 %, it should be right about that often."""
    said, right = [], []
    for seed in range(240):
        sc = generate_scenario(10_000 + seed, M)
        p = _posterior(readings(sc, [Test("gain", C.f0), Test("gain", 1.4 * C.f0)])).probabilities
        said.append(p.max())
        right.append(p.argmax() == sc.h_index)
    assert np.mean(right) == pytest.approx(np.mean(said), abs=0.09)


def test_impossible_reading_is_flagged_not_diagnosed():
    inv = Investigation(C, M, I, None)
    inv.record(Measurement(Test("gain", C.f0), 0.0))
    inv.record(Measurement(Test("gain", C.f0 / 16), -30.0))  # e.g. an open inductor
    assert inv.verdict().status == "misfit"


def test_non_finite_reading_is_rejected():
    with pytest.raises(ValueError):
        FaultPosterior(C, M, I).update(Measurement(Test("gain", C.f0), float("nan")))


@pytest.mark.parametrize("circuit", [RLCCircuit(1000, 1e-3, 1e-6), RLCCircuit(5, 1e-3, 10e-9), RLCCircuit(50, 1.0, 10e-6)])
def test_other_circuits_stay_numerically_healthy(circuit):
    """Very damped, very resonant and low-frequency designs."""
    sc = generate_scenario(21, M, 3)
    inv = Investigation(circuit, M, I, sc)
    inv.record(inv.simulate(inv.first_test))
    for _ in range(4):
        inv.record(inv.simulate(inv.ranking[0].test))
    p = inv.posterior.probabilities
    assert np.isfinite(p).all() and p.sum() == pytest.approx(1)
    assert p[3] > 0.5
    assert len(candidate_tests(circuit)) == 87


@pytest.mark.parametrize("h", range(8, 13))
@pytest.mark.parametrize("seed", range(4))
def test_open_and_short_faults_are_found(h, seed):
    inv = Investigation(C, M, I, generate_scenario(600 + seed, M, h))
    test = inv.first_test
    while True:
        inv.record(inv.simulate(test))
        if inv.verdict().status != "open":
            break
        test = inv.ranking[0].test
    assert inv.verdict().status == "confirmed"
    assert inv.posterior.probabilities.argmax() == h
