"""One complete investigation: hidden unit + instruments + inference + planner."""
from __future__ import annotations

from dataclasses import dataclass

from .circuit import RLCCircuit
from .faults import FaultModel, Scenario, noise_rng
from .inference import FaultPosterior
from .measurement import KINDS, Instruments, Measurement, Test, format_prob
from .planner import RankedTest, rank_tests

CONFIDENT = 0.95  # probability needed before naming a fault
MIN_GAIN = 0.02  # bits; below this no remaining test is worth doing
MISFIT = 1e-3  # p-value under which the model cannot explain the data


@dataclass(frozen=True)
class Verdict:
    status: str  # "open", "confirmed", "ambiguous", "misfit", "budget"
    headline: str
    detail: str


class Investigation:
    """Pass a `scenario` for a simulated unit, or None to type in real readings."""

    def __init__(self, circuit: RLCCircuit, model: FaultModel, instruments: Instruments,
                 scenario: Scenario | None, max_tests: int = 8, kinds=KINDS,
                 n_particles: int = 1000):
        self.circuit, self.model, self.instruments = circuit, model, instruments
        self.scenario, self.max_tests, self.kinds = scenario, max_tests, tuple(kinds)
        self.posterior = FaultPosterior(circuit, model, instruments, n_particles)
        self.original: Investigation | None = None  # set when this case checks a repair
        self.replaced: tuple = ()
        self.log: list[dict] = []  # one entry per measurement
        self._ranking: list[RankedTest] | None = None

    @property
    def first_test(self) -> Test:
        """The symptom check used to open every case: gain at the design resonance."""
        return Test("gain" if "gain" in self.kinds else self.kinds[0], self.circuit.f0)

    @property
    def total_cost(self) -> float:
        return sum(e["cost"] for e in self.log)

    @property
    def ranking(self) -> list[RankedTest]:
        """Candidate tests, best first. Recomputed after every measurement."""
        if self._ranking is None:
            self._ranking = rank_tests(self.posterior, self.kinds)
        return self._ranking

    def simulate(self, test: Test) -> Measurement:
        if self.scenario is None:
            raise RuntimeError("No simulated unit: enter the reading by hand")
        rng = noise_rng(self.scenario.seed, len(self.log))
        return self.instruments.measure(test, self.scenario.theta, self.circuit, rng)

    def record(self, m: Measurement, chosen_by: str = "user") -> None:
        before = self.posterior.probabilities
        gain = None
        if self.log:
            gain = next((r.eig for r in self.ranking if r.test.same_as(m.test)), None)
        # What each hypothesis predicted BEFORE seeing the reading (honest evidence).
        predicted = [self.posterior.predict_reading(h, m.test) for h in range(len(before))]
        self.posterior.update(m)
        self.log.append({
            "predicted": predicted,
            "measurement": m, "chosen_by": chosen_by, "expected_bits": gain,
            "before": before, "after": self.posterior.probabilities,
            "cost": self.instruments.cost[m.test.kind],
        })
        self._ranking = None

    def verdict(self) -> Verdict:
        p = self.posterior.probabilities
        best = int(p.argmax())
        name = self.model.names[best]
        if not self.log:
            return Verdict("open", "No measurements yet", "Take the first reading to begin.")
        if self.posterior.fit_p_value() < MISFIT:
            return Verdict("misfit", "Outside the fault model",
                           "No modelled fault explains these readings. Possible "
                           "causes: two severe faults together, a wiring error, a misread value, or more noise "
                           "than configured. The probabilities below should not be trusted.")
        if self.original is not None and p[best] >= CONFIDENT:
            if len(self.log) < 2:
                return Verdict("open", "One more reading needed", "A repair is never signed off on a single reading.")
            if best == 0:
                return Verdict("confirmed", "Repair verified",
                               f"All parts now test within tolerance, probability {format_prob(p[0])} after {len(self.log)} new readings.")
            return Verdict("confirmed", f"Repair incomplete, {name}",
                           f"Something is still wrong: probability {format_prob(p[best])} after {len(self.log)} new readings.")
        if p[best] >= CONFIDENT:
            return Verdict("confirmed", name, f"Probability {format_prob(p[best])} after {len(self.log)} reading{'s' if len(self.log) != 1 else ''}.")
        rivals = [self.model.names[i] for i in p.argsort()[::-1] if p[i] >= 0.05]
        if max((r.eig for r in self.ranking), default=0) < MIN_GAIN:
            return Verdict("ambiguous", "Ambiguous: " + " or ".join(rivals),
                           "None of the available tests is expected to separate these explanations.")
        if len(self.log) >= self.max_tests:
            return Verdict("budget", "Not proven: " + " or ".join(rivals),
                           "The measurement budget is used up before any explanation reached 95 %.")
        return Verdict("open", f"Leading: {name} ({p[best]:.0%})",
                       f"Another measurement is needed. Still possible: {', '.join(rivals)}.")
