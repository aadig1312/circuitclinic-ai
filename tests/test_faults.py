import numpy as np
import pytest

from circuitclinic.circuit import RLCCircuit
from circuitclinic.faults import FAULTY, HARD_FAULTS, HYPOTHESES, N_DRIFT, FaultModel, generate_scenario, noise_rng
from circuitclinic.measurement import Instruments, Test

M = FaultModel()


def test_same_seed_same_unit_and_same_noise():
    assert generate_scenario(7) == generate_scenario(7)
    assert generate_scenario(7) != generate_scenario(8)
    assert noise_rng(7, 2).normal() == noise_rng(7, 2).normal()


def test_hidden_truth_is_not_printed():
    text = repr(generate_scenario(3))
    assert "theta" not in text and "h_index" not in text


@pytest.mark.parametrize("h", range(8))
def test_samples_respect_the_hypothesis(h):
    size = np.abs(M.sample(h, 5000, np.random.default_rng(0)))
    good, bad = size[:, ~FAULTY[h]], size[:, FAULTY[h]]
    assert (good <= np.log(1 + M.tolerance) + 1e-12).all()
    assert (bad >= np.log(M.min_factor)).all() and (bad <= np.log(M.max_factor)).all()


def test_scenario_frequencies_follow_the_prior():
    h = np.bincount([generate_scenario(s).h_index for s in range(3000)], minlength=13) / 3000
    np.testing.assert_allclose(h, M.prior, atol=0.03)


@pytest.mark.parametrize("h", range(N_DRIFT))
def test_log_density_integrates_to_one(h):
    """Importance-sample each prior from a wide uniform box."""
    rng = np.random.default_rng(h)
    t, box = np.log(1.05), np.log(2.6)
    half = np.where(FAULTY[h], box, t)
    x = rng.uniform(-1, 1, (200_000, 3)) * half
    dens = np.exp(M.log_density(np.broadcast_to(x, (13, *x.shape)))[h])
    assert dens.mean() * np.prod(2 * half) == pytest.approx(1, abs=0.03)


@pytest.mark.parametrize("kind", ["gain", "phase", "current"])
def test_noise_matches_the_stated_level(kind):
    c, ins, rng = RLCCircuit(), Instruments(), np.random.default_rng(0)
    test = Test(kind, 5 * c.f0)
    y = [ins.measure(test, np.zeros(3), c, rng).value for _ in range(4000)]
    mean, sd = ins.predict(kind, test.freq, np.zeros(3), c)
    assert np.mean(y) == pytest.approx(mean, abs=4 * sd / np.sqrt(4000))
    assert np.std(y) == pytest.approx(sd, rel=0.05)


def test_weak_signals_are_noisier():
    c, ins = RLCCircuit(), Instruments()
    assert ins.predict("gain", 8 * c.f0, np.zeros(3), c)[1] > 3 * ins.predict("gain", c.f0, np.zeros(3), c)[1]


def test_bad_settings_are_rejected():
    with pytest.raises(ValueError):
        FaultModel(tolerance=0)
    with pytest.raises(ValueError):
        Test("resistance", 100)
    with pytest.raises(ValueError):
        Test("gain", -5)


@pytest.mark.parametrize("h", range(N_DRIFT, len(HYPOTHESES)))
def test_hard_fault_density_integrates_to_one(h):
    _, _, axis, lo, hi = HARD_FAULTS[h - N_DRIFT]
    rng = np.random.default_rng(h)
    t = np.log(1.05)
    x = rng.uniform(-t, t, (100_000, 3))
    x[:, axis] = rng.uniform(lo, hi, 100_000)
    dens = np.exp(M.log_density(np.broadcast_to(x, (13, *x.shape)))[h])
    assert dens.mean() * (2 * t) ** 2 * (hi - lo) == pytest.approx(1, abs=0.03)


def _reading(kind, ratio, theta):
    c = RLCCircuit()
    return Instruments(floor=1e-9).predict(kind, ratio * c.f0, np.array(theta, float), c)[0]


def test_hard_faults_behave_like_the_real_thing():
    """Each result is checked against the circuit you would draw by hand."""
    c = RLCCircuit()
    w = 2 * np.pi * c.f0
    big, tiny = np.log(1e6), np.log(1e-5)
    db = lambda x: 20 * np.log10(abs(x))  # noqa: E731
    assert _reading("gain", 1, [big, 0, 0]) < -80  # series open: nothing gets through
    assert _reading("current", 1, [big, 0, 0]) < -150
    assert _reading("gain", 1, [0, 0, tiny]) == pytest.approx(0, abs=0.01)  # C open: output equals input
    assert _reading("current", 1, [0, 0, tiny]) < -140
    # R short: a pure LC divider. Checked away from resonance.
    assert _reading("gain", 0.5, [np.log(1e-6), 0, 0]) == pytest.approx(db(1 / (1 - 0.25)), abs=0.01)
    # L short: a plain RC low-pass.
    assert _reading("gain", 1, [0, np.log(1e-6), 0]) == pytest.approx(db(1 / (1 + 1j * w * c.R * c.C)), abs=0.01)
    # C short of r ohm: a divider R + jwL over r.
    m = 1000.0
    r = c.z0 / m
    assert _reading("gain", 1, [0, 0, np.log(m)]) == pytest.approx(db(r / (r + c.R + 1j * w * c.L)), abs=0.01)
    assert _reading("current", 1, [0, 0, np.log(m)]) == pytest.approx(db(1 / (r + c.R + 1j * w * c.L)), abs=0.01)


@pytest.mark.skipif(not __import__("circuitclinic.spice", fromlist=["x"]).available(), reason="ngspice not installed")
def test_shorted_capacitor_matches_ngspice():
    """ngspice run with a real 0.5 ohm resistor across the output instead of C."""
    import subprocess
    c, r = RLCCircuit(), 0.5
    net = f"""short
V1 in 0 AC 1
R1 in a {c.R}
L1 a out {c.L}
R2 out 0 {r}
.control
set numdgt=10
ac lin 1 {c.f0} {c.f0}
print vdb(out) db(i(V1))
quit
.endc
.end
"""
    text = subprocess.run(["ngspice", "-b"], input=net, capture_output=True, text=True, timeout=60).stdout
    val = [float(line.split("=")[1]) for line in text.splitlines() if "=" in line and "db" in line]
    th = [0, 0, np.log(c.z0 / r)]
    assert _reading("gain", 1, th) == pytest.approx(val[0], abs=1e-3)
    assert _reading("current", 1, th) == pytest.approx(val[1], abs=1e-3)
