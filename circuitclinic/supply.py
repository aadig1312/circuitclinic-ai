"""Medical power-supply filter with realistic parts, including capacitor ageing.

    Vin --- Rs --- L ---+--------+--- Vout
                        C        |
                       ESR     Rload
                        |        |
                       GND      GND

Rs  = choke winding plus solder joints (series path)
ESR = the capacitor's own internal resistance (equivalent series resistance)

Why this model exists: electrolytic capacitors, common in power supplies, age by
losing capacitance WHILE their internal resistance rises. That is one faulty
part with two linked changes. The basic RLC model has no ESR, so it can only
explain an aged capacitor by blaming other parts (measured in
scripts/run_supply_benchmark.py).

A state is four log-multipliers: (Rs, L, C, ESR). Hypotheses are about PARTS:
joint, choke, capacitor. The values are an invented training example, not taken
from any real product. The unit is assumed removed, unpowered and discharged,
driven by a signal generator, with a known load resistor fitted.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.stats import truncnorm

from .faults import Scenario, generate_scenario
from .investigation import Investigation
from .measurement import KINDS, Instruments

PARTS = ("joint", "choke", "capacitor")
COORDS = {"joint": (0,), "choke": (1,), "capacitor": (2, 3)}  # which parameters belong to a part
VALUE_NAMES = ("Series resistance (winding + joints)", "Choke inductance", "Capacitance", "Capacitor ESR")
UNITS = ("Ω", "H", "F", "Ω")
OWNER = (0, 1, 2, 2)  # parameter -> index in PARTS

_DRIFT = ((), ("joint",), ("choke",), ("capacitor",), ("joint", "choke"), ("joint", "capacitor"),
          ("choke", "capacitor"), PARTS)
HYPOTHESES = _DRIFT + (("joint", "choke"), ("capacitor",), ("choke",), ("capacitor",))
N_DRIFT = len(_DRIFT)
SERIES_OPEN, CAP_OPEN, CHOKE_SHORT, CAP_SHORT = range(N_DRIFT, N_DRIFT + 4)
NAMES = ("Healthy", "Bad joint", "Choke fault", "Aged capacitor", "Bad joint + choke fault", "Bad joint + aged capacitor",
         "Choke fault + aged capacitor", "All three parts", "Open in series path", "Capacitor open", "Choke shorted", "Capacitor shorted")
FAULTY = np.array([[p in h for p in PARTS] for h in HYPOTHESES])


@dataclass(frozen=True)
class SupplyFilter:
    """Design values. These sizes can be built and measured on a student bench."""

    Rs: float = 0.10
    L: float = 100e-6
    C: float = 100e-6
    ESR: float = 0.20
    Rload: float = 47.0

    def __post_init__(self):
        if not all(np.isfinite(v) and v > 0 for v in (*self.values, self.Rload)):
            raise ValueError("Every design value must be a positive number")

    @property
    def values(self) -> np.ndarray:
        return np.array([self.Rs, self.L, self.C, self.ESR])

    @property
    def f0(self) -> float:
        return float(1 / (2 * np.pi * np.sqrt(self.L * self.C)))

    @property
    def z0(self) -> float:
        return float(np.sqrt(self.L / self.C))

    def respond(self, freq, theta):
        """Complex voltage gain and input current per volt."""
        x = self.values * np.exp(theta)
        w = 2 * np.pi * np.asarray(freq, dtype=float)
        z_cap = x[..., 3] + 1 / (1j * w * x[..., 2])
        shunt = z_cap * self.Rload / (z_cap + self.Rload)
        series = x[..., 0] + 1j * w * x[..., 1]
        y = 1 / (series + shunt)
        return shunt * y, y


# Range of the log-multiplier for each parameter.
_L = np.log
GOOD = np.array([_L(1.20), _L(1.10), _L(1.20), _L(1.30)])  # healthy: normal, cut off at +/- this
# Faulty ranges start where the healthy range ends, so a mild fault is still a fault, and
# reach well past typical end-of-life limits. Version 0.4 used the narrow ranges below and
# gave confident wrong answers outside them (scripts/run_supply_benchmark.py measures this).
BAD = np.array([[_L(1.20), _L(60.0)],  # joint: resistance only goes up
                [_L(0.10), _L(0.90)],  # choke: shorted turns, inductance only goes down
                [_L(0.12), _L(1.00)],  # aged capacitor: up to 88 % of the capacitance lost ...
                [_L(1.30), _L(20.0)]])  # ... with an ESR up to 20 times higher
NARROW = np.array([[_L(2.0), _L(20.0)], [_L(0.25), _L(0.70)], [_L(0.30), _L(0.80)], [_L(2.0), _L(10.0)]])
HARD = {SERIES_OPEN: {0: (_L(1e5), _L(1e8))},
        CAP_OPEN: {2: (_L(1e-5), _L(1e-3))},
        CHOKE_SHORT: {1: (_L(1e-4), _L(1e-2))},
        # A shorted capacitor is a small plain resistance (0.01 to 0.05 ohm here).
        CAP_SHORT: {2: (_L(1e4), _L(1e6)), 3: (_L(0.05), _L(0.25))}}


@dataclass(frozen=True)
class SupplyModel:
    """Fault ranges and starting probabilities. These are assumptions, not failure statistics."""

    prior: tuple = (0.17, 0.12, 0.12, 0.16, 0.07, 0.09, 0.07, 0.04, 0.04, 0.04, 0.04, 0.04)
    narrow: bool = False  # True: the old, narrower ranges (kept for comparison)
    fixed_esr: bool = False  # True: pretend ESR never changes (used for the ablation study)

    names = NAMES
    hypotheses = HYPOTHESES
    n_drift = N_DRIFT

    def __post_init__(self):
        if len(self.prior) != len(HYPOTHESES) or abs(sum(self.prior) - 1) > 1e-9 or min(self.prior) <= 0:
            raise ValueError("prior needs one positive value per hypothesis, adding up to 1")

    def _bad(self, h):
        """{parameter: (low, high)} for the faulty parameters of hypothesis h."""
        if h >= N_DRIFT:
            return HARD[h]
        table = NARROW if self.narrow else BAD
        bad = {i: tuple(table[i]) for part in HYPOTHESES[h] for i in COORDS[part]}
        if self.fixed_esr:
            bad.pop(3, None)
        return bad

    def sample(self, h: int, n: int, rng) -> np.ndarray:
        out = truncnorm.rvs(-3, 3, scale=GOOD / 3, size=(n, 4), random_state=rng)
        for i, (lo, hi) in self._bad(h).items():
            out[:, i] = rng.uniform(lo, hi, n)
        return out

    def log_density(self, theta) -> np.ndarray:
        """log p(theta | hypothesis) for theta shaped (hypotheses, n, 4)."""
        s = GOOD / 3
        norm = np.log(s * np.sqrt(2 * np.pi) * 0.9973002039367398)
        lp = np.where(np.abs(theta) <= GOOD, -0.5 * (theta / s) ** 2 - norm, -np.inf)
        for h in range(len(HYPOTHESES)):
            for i, (lo, hi) in self._bad(h).items():
                x = theta[h, :, i]
                lp[h, :, i] = np.where((x >= lo) & (x <= hi), -np.log(hi - lo), -np.inf)
        return lp.sum(-1)


DESIGN = SupplyFilter()
# Design values that users may enter. scripts/run_round3_benchmark.py tests circuits drawn from these ranges.
DESIGN_LIMITS = {"Rs": (0.01, 1.0), "L": (10e-6, 10e-3), "C": (10e-6, 4700e-6), "ESR": (0.01, 1.0), "Rload": (5.0, 1000.0)}


def check_design(c: SupplyFilter) -> str | None:
    """Why a circuit is outside what we tested, in plain words, or None."""
    if not 50 <= c.f0 <= 10_000:
        return "This filter's natural frequency is outside the 50 Hz to 10 kHz range we tested."
    if c.Rs + c.ESR > 2 * c.z0:
        return "Resistance hides the choke and capacitor in this filter, so their faults would look alike."
    if c.Rload < 2 * c.z0:
        return "The load is too heavy for this filter, so it hides faults."
    return None


def random_design(rng) -> SupplyFilter:
    """A random circuit that passes check_design. Used for testing."""
    while True:
        c = SupplyFilter(**{k: float(np.exp(rng.uniform(np.log(lo), np.log(hi)))) for k, (lo, hi) in DESIGN_LIMITS.items()})
        if check_design(c) is None:
            return c


# "Field mode": real circuits never match the equations exactly, so allow for model error as
# well as meter error. Calibrated on separate units from blind_bench.py (typical difference:
# gain 0.17 dB, phase 1.7 degrees, current 0.23 dB). Used whenever readings are typed in.
FIELD_SIGMA = {"gain": 0.20, "phase": 2.0, "current": 0.27}


def field_instruments() -> Instruments:
    return Instruments(sigma=dict(FIELD_SIGMA))


DEMO_SEED, DEMO_H = 22, 5  # fixed teaching case: bad joint + aged capacitor


def supply_case(seed: int | None = DEMO_SEED, h: int | None = DEMO_H, kinds=KINDS, instruments=None, circuit: SupplyFilter = DESIGN) -> Investigation:
    """A hidden simulated unit, or seed=None to type in real readings. `circuit` holds the design values."""
    model = SupplyModel()
    # The teaching unit was drawn from the narrower ranges and is kept unchanged.
    unit = None if seed is None else generate_scenario(seed, SupplyModel(narrow=(seed, h) == (DEMO_SEED, DEMO_H)), h)
    return Investigation(circuit, model, instruments or (field_instruments() if seed is None else Instruments()), unit, kinds=kinds)


def run_to_end(inv: Investigation) -> Investigation:
    test = inv.first_test if not inv.log else inv.ranking[0].test
    while inv.verdict().status == "open":
        inv.record(inv.simulate(test), "planner")
        if inv.verdict().status == "open":
            test = inv.ranking[0].test
    return inv


# ----- repair ------------------------------------------------------------
def fix_probability(h: int, parts) -> float:
    """Chance that renewing `parts` removes every fault if hypothesis h is true.
    A break in the series path is equally likely in the joint or the choke winding."""
    if h == SERIES_OPEN:
        return len({"joint", "choke"} & set(parts)) / 2
    return float(set(HYPOTHESES[h]) <= set(parts))


def repair_options(post) -> list[tuple[tuple, float]]:
    """[(parts, probability that no fault remains)], best first, then fewest parts."""
    p = post.probabilities
    rows = [(q, float(sum(p[h] * fix_probability(h, q) for h in range(len(p))))) for q in _DRIFT[1:]]
    return sorted(rows, key=lambda r: (-round(r[1], 2), len(r[0])))


def recommended_repair(post, enough: float = 0.95) -> tuple[tuple, float]:
    return min((r for r in repair_options(post) if r[1] >= enough), key=lambda r: (len(r[0]), -r[1]))


def broken_parts(sc: Scenario) -> tuple:
    """The parts that are really faulty. A series break is in the joint or the choke winding, never both."""
    if sc.h_index == SERIES_OPEN:
        return (str(np.random.default_rng([sc.seed, 6]).choice(["joint", "choke"])),)
    return HYPOTHESES[sc.h_index]


def repaired_unit(sc: Scenario, parts, model: SupplyModel) -> Scenario:
    """The hidden unit after the technician really renews `parts`."""
    seed = sc.seed + 5_000_000
    rng = np.random.default_rng([seed, 1])
    fresh, theta = model.sample(0, 1, rng)[0], np.array(sc.theta)
    if sc.h_index == SERIES_OPEN:
        left = () if broken_parts(sc)[0] in parts else ("joint", "choke")
        if left == ():
            theta[0] = fresh[0]
    else:
        left = tuple(q for q in HYPOTHESES[sc.h_index] if q not in parts)
    for q in parts:
        for i in COORDS[q]:
            if not (sc.h_index == SERIES_OPEN and i == 0):
                theta[i] = fresh[i]
    if not left:
        h = 0
    elif sc.h_index >= N_DRIFT:
        h = sc.h_index
    else:
        h = _DRIFT.index(left)
    return Scenario(seed, h, tuple(map(float, theta)), NAMES)


def start_verification(inv: Investigation, parts) -> Investigation:
    """Check a repair with fresh readings only. Half the starting belief is 'the
    repair worked as predicted', half is the ordinary one, so it can still fail."""
    p = inv.posterior.probabilities
    predicted = np.zeros(len(HYPOTHESES))
    for h, need in enumerate(HYPOTHESES):
        if h < N_DRIFT:
            predicted[_DRIFT.index(tuple(q for q in need if q not in parts))] += p[h]
        else:
            ok = fix_probability(h, parts)
            predicted[0] += p[h] * ok
            predicted[h] += p[h] * (1 - ok)
    prior = 0.5 * predicted + 0.5 * np.array(SupplyModel().prior)
    model = replace(inv.model, prior=tuple(float(x) for x in prior / prior.sum()))
    unit = None if inv.scenario is None else repaired_unit(inv.scenario, parts, inv.model)
    check = Investigation(inv.circuit, model, inv.instruments, unit, inv.max_tests, inv.kinds)
    check.original, check.replaced = inv, tuple(parts)
    return check


# ----- plain-language results ----------------------------------------------
ACTION_FOR = {"joint": "Clean and re-solder the joints, and check the winding", "choke": "Replace the choke",
              "capacitor": "Replace the capacitor"}


def part_rows(inv: Investigation, h: int) -> list[dict]:
    """Estimated value of every parameter if explanation h is true."""
    from .explain import eng
    est, rows = inv.posterior.component_estimate(h), []
    hard = HARD.get(h, {})
    for i, name in enumerate(VALUE_NAMES):
        mid, lo, hi = est[i] * inv.circuit.values[i]
        row = {"Value": name, "Design": eng(inv.circuit.values[i], UNITS[i])}
        if i in hard or (h in (CAP_OPEN, CAP_SHORT) and OWNER[i] == 2) or (h == SERIES_OPEN and i == 1):
            row |= {"Estimate": "Not a working part", "90 % range": "", "Judgement": "Suspect: open" if h == SERIES_OPEN else NAMES[h]}
        else:
            row |= {"Estimate": eng(mid, UNITS[i]), "90 % range": f"{eng(lo, UNITS[i])} to {eng(hi, UNITS[i])}",
                    "Judgement": "Faulty" if FAULTY[h, OWNER[i]] else "Within tolerance"}
        rows.append(row)
    return rows


def describe_truth(sc: Scenario, circuit: SupplyFilter = DESIGN) -> str:
    from .explain import eng
    if sc.h_index >= N_DRIFT:
        return NAMES[sc.h_index]
    real = circuit.values * np.exp(sc.theta)
    return ", ".join(f"{n} {eng(v, u)}" for n, v, u in zip(("series resistance", "inductance", "capacitance", "ESR"), real, UNITS))
