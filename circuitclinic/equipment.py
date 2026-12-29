"""Hospital equipment case: a SIMULATED power-supply filter.

This is an invented, simplified example. It is not taken from any real product,
and no real medical device has been tested with this software.
"""
from __future__ import annotations

from dataclasses import dataclass

from .circuit import RLCCircuit
from .faults import FaultModel, Scenario, generate_scenario
from .investigation import Investigation
from .measurement import KINDS, Instruments


@dataclass(frozen=True)
class EquipmentProfile:
    name: str
    asset_id: str
    location: str
    subsystem: str
    role: str
    circuit: RLCCircuit


PROFILE = EquipmentProfile(
    name="Patient monitor (fictional training unit)",
    asset_id="TRAINING-001",
    location="Hospital workshop, disconnected from patients and mains",
    subsystem="Power-supply output filter",
    role="Removes electrical ripple, so the electronics behind it get a clean supply.",
    circuit=RLCCircuit(R=4.7, L=470e-6, C=4.7e-6),
)


def symptom(inv: Investigation) -> str:
    """Plain-language symptom, worked out from the opening reading only."""
    if not inv.log:
        return "Unit reported faulty. No readings yet."
    m = inv.log[0]["measurement"]
    mean, sd = inv.log[0]["predicted"][0]  # what a healthy unit should read
    if m.test.kind != "gain":
        return "Opening reading taken."
    diff = m.value - mean
    if m.value < -30:
        return "Almost no signal comes out of the filter."
    if diff < -2.5 * sd:
        return "The filter's response is weaker than it should be at its tuning frequency."
    if diff > 2.5 * sd:
        return "The filter's response is stronger than it should be at its tuning frequency."
    return "The first reading looks normal, but the unit was reported faulty."


# Fixed demonstration case. The values are fixed; every result is computed live.
DEMO_SEED = 6
DEMO_H_INDEX = 5


def demo_scenario() -> Scenario:
    return generate_scenario(DEMO_SEED, FaultModel(), h_index=DEMO_H_INDEX)


def equipment_investigation(scenario: Scenario | None = None, kinds=KINDS) -> Investigation:
    return Investigation(PROFILE.circuit, FaultModel(), Instruments(), scenario or demo_scenario(), kinds=kinds)
