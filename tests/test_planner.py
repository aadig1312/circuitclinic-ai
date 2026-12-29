import numpy as np
import pytest

from circuitclinic.benchmark import paired_difference, summarise, wilson
from circuitclinic.circuit import RLCCircuit
from circuitclinic.faults import FaultModel, generate_scenario
from circuitclinic.inference import FaultPosterior
from circuitclinic.investigation import Investigation
from circuitclinic.measurement import Instruments, Measurement, Test
from circuitclinic.planner import expected_information_gain, rank_tests

C, M, I = RLCCircuit(), FaultModel(), Instruments()

DRIFT = FaultModel(prior=(0.2, 0.15, 0.15, 0.15, 0.1, 0.1, 0.1, 0.05 - 5e-9, *[1e-9] * 5))  # opens and shorts ruled out


def fresh(seed=0, n=1000):
    return FaultPosterior(C, M, I, n_particles=n, seed=seed)


def test_eig_matches_direct_monte_carlo():
    """Reference: E[log2 p(y|h)/p(y)] with exact Gaussian mixtures, no binning."""
    post = fresh(n=1000)
    post.update(Measurement(Test("gain", C.f0), 7.0))
    tests = [Test("gain", 1.4 * C.f0), Test("current", 0.5 * C.f0), Test("phase", 0.7 * C.f0)]
    fast = expected_information_gain(post, tests)
    rng = np.random.default_rng(1)
    p = post.probabilities
    for t, value in zip(tests, fast):
        mean, sd = I.predict(t.kind, t.freq, post.theta, C)
        hs = rng.choice(13, 1500, p=p)
        idx = [rng.choice(post.n, p=post.weights[h] / post.weights[h].sum()) for h in hs]
        y = mean[hs, idx] + sd[hs, idx] * rng.standard_normal(1500)
        dens = np.stack([(post.weights[h] / sd[h] * np.exp(-0.5 * ((y[:, None] - mean[h]) / sd[h]) ** 2)).sum(1)
                         for h in range(13)])
        ref = np.mean(np.log2(dens[hs, np.arange(1500)] / (p @ dens)))
        assert value == pytest.approx(ref, abs=0.15)


def test_eig_is_never_negative_and_never_exceeds_current_uncertainty():
    post = fresh()
    r = rank_tests(post)
    assert all(0 <= x.eig <= post.entropy_bits + 1e-9 for x in r)


def test_useless_test_scores_near_zero():
    """At very low frequency every circuit without a break or short has gain 1."""
    good, useless = expected_information_gain(
        FaultPosterior(C, DRIFT, I), [Test("gain", 1.4 * C.f0), Test("gain", C.f0 / 200)])
    assert good > 1 and useless < 0.05


def test_repeating_a_test_is_worth_little_and_is_removed_from_the_menu():
    post = fresh()
    t = Test("gain", C.f0)
    before = expected_information_gain(post, [t])[0]
    post.update(Measurement(t, 9.5))
    assert expected_information_gain(post, [t])[0] < 0.3 * before
    assert not any(r.test.same_as(t) for r in rank_tests(post))


def test_cost_changes_the_ranking():
    post = fresh()
    post.update(Measurement(Test("gain", C.f0), 7.0))
    cheap = rank_tests(post)
    post.instruments = Instruments(cost={"gain": 50.0, "phase": 50.0, "current": 0.1})
    assert rank_tests(post)[0].test.kind == "current"
    assert cheap[0].score >= cheap[-1].score


def test_recommendation_changes_after_new_evidence():
    inv = Investigation(C, M, I, generate_scenario(13, M, 5))
    inv.record(inv.simulate(inv.first_test))
    a = inv.ranking[0].test
    inv.record(inv.simulate(a))
    assert not inv.ranking[0].test.same_as(a)


def test_investigation_is_repeatable():
    def run():
        inv = Investigation(C, M, I, generate_scenario(13, M, 5))
        inv.record(inv.simulate(inv.first_test))
        inv.record(inv.simulate(inv.ranking[0].test))
        return inv.posterior.probabilities, inv.log[-1]["measurement"]
    (p, m), (q, n) = run(), run()
    np.testing.assert_array_equal(p, q)
    assert m == n


def test_benchmark_statistics_on_a_hand_worked_example():
    base = dict(strategy="x", seed=0, p_true=[0] * 3, tests=[], seconds=[0.1] * 3, cost=[1.0, 2.0, 3.0])
    cases = [
        base | dict(h=1, top=[1, 1, 1], p_top=[0.5, 0.96, 0.99]),  # right, stops at 2, cost 3
        base | dict(h=2, top=[3, 2, 2], p_top=[0.97, 0.9, 0.99]),  # confidently wrong at 1, cost 1
        base | dict(h=4, top=[4, 4, 4], p_top=[0.3, 0.4, 0.5]),  # undecided, uses all 3, cost 6
    ]
    s = summarise(cases)
    assert s["confident_correct"] == pytest.approx(1 / 3)
    assert s["confident_wrong"] == pytest.approx(1 / 3)
    assert s["undecided"] == pytest.approx(1 / 3)
    assert s["mean_tests"] == pytest.approx(2)
    assert s["mean_cost"] == pytest.approx(10 / 3)
    assert s["accuracy_by_test"] == pytest.approx([2 / 3, 1, 1], abs=1e-4)
    lo, hi = wilson(50, 100)
    assert (lo, hi) == pytest.approx((0.4038, 0.5962), abs=1e-3)
    assert paired_difference([3, 4], [1, 2])[0] == 2
