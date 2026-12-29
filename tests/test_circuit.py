"""Digital twin: analytical limits and two independent solvers."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from circuitclinic import spice
from circuitclinic.circuit import RLCCircuit, admittance, magnitude_db, phase_deg, transfer_function

C0 = RLCCircuit()


def test_low_frequency_gain_is_one():
    assert abs(transfer_function(1e-3, *C0.values)) == pytest.approx(1, abs=1e-9)


def test_gain_at_resonance_equals_q_and_phase_is_minus_90():
    h = transfer_function(C0.f0, *C0.values)
    assert abs(h) == pytest.approx(C0.Q, rel=1e-9)
    assert phase_deg(h) == pytest.approx(-90, abs=1e-6)


def test_high_frequency_slope_is_minus_40_db_per_decade():
    a, b = magnitude_db(transfer_function(np.array([1e3, 1e4]) * C0.f0, *C0.values))
    assert b - a == pytest.approx(-40, abs=1e-3)


@pytest.mark.parametrize("R,L,C", [(100, 10e-3, 100e-9), (1000, 1e-3, 1e-6), (5, 1e-6, 1e-9)])
def test_matches_complex_nodal_analysis(R, L, C):
    """Solve the 2-node circuit as linear equations, without using the H formula."""
    f0 = RLCCircuit(R, L, C).f0
    for f in f0 * np.logspace(-2, 2, 25):
        s = 2j * np.pi * f
        yR, yL, yC = 1 / R, 1 / (s * L), s * C
        v = np.linalg.solve(np.array([[yR + yL, -yL], [-yL, yL + yC]]), np.array([yR, 0]))
        assert transfer_function(f, R, L, C) == pytest.approx(v[1], rel=1e-9)
        assert admittance(f, R, L, C) == pytest.approx((1 - v[0]) * yR, rel=1e-6)


def test_matches_time_domain_simulation():
    """Integrate the differential equations and compare the steady-state sine."""
    R, L, C = C0.values
    f = 0.8 * C0.f0
    w = 2 * np.pi * f
    t_end = 60 / f
    t = np.linspace(t_end - 4 / f, t_end, 4001)[:-1]
    sol = solve_ivp(lambda t, x: [(np.sin(w * t) - R * x[0] - x[1]) / L, x[0] / C],
                    (0, t_end), [0, 0], t_eval=t, rtol=1e-9, atol=1e-12)
    phasor = 2j * np.mean(sol.y[1] * np.exp(-1j * w * t))
    assert phasor == pytest.approx(transfer_function(f, R, L, C), rel=1e-4)


@pytest.mark.skipif(not spice.available(), reason="ngspice not installed")
@pytest.mark.parametrize("mult", [(1, 1, 1), (1.8, 1, 0.6), (0.4, 2.2, 1.3)])
def test_matches_ngspice(mult):
    c = C0.scaled(mult)
    f, h, y = spice.ac_analysis(c, C0.f0 / 50, C0.f0 * 50)
    assert len(f) > 100
    np.testing.assert_allclose(transfer_function(f, *c.values), h, rtol=1e-6)
    np.testing.assert_allclose(admittance(f, *c.values), y, rtol=1e-6)


@pytest.mark.parametrize("bad", [dict(R=0), dict(L=-1), dict(C=float("nan"))])
def test_invalid_values_are_rejected(bad):
    with pytest.raises(ValueError):
        RLCCircuit(**bad)
