# Project specification

**Product:** CircuitClinic AI. **Team:** NexForge AI. **Event:** OpenVerse '26.
**Title:** Adaptive, Simulation-Guided Diagnosis of Analog Circuit Faults.
**Tagline:** Don't just identify the fault. Discover which test will prove it.

## Problem
Different faults in an analog circuit can produce the same symptom. A list of possible faults does not tell the
engineer what to do next. CircuitClinic AI keeps all explanations open, recommends the most informative next
measurement, and updates its conclusion after each reading.

## Users
Technicians and students who repair or study electronic equipment, and researchers. The first application is hospital equipment, shown with a simulated training unit. We diagnose equipment electronics, not diseases or patients.

## Scope of version 0.3
| Item | Decision |
|---|---|
| Circuit | Series RLC low-pass, output across C, any positive R, L, C |
| Explanations | 13: healthy; drift in R, L, C, R+L, R+C, L+C, R+L+C; break in the series path; C open; R, L or C shorted |
| Demo circuit | Simulated power-supply filter: 4.7 Ω, 470 µH, 4.7 µF |
| Fault | Drift beyond 3 × tolerance (15 % at the default 5 %), up to a factor of 2.5 either way |
| Tests | Output voltage gain, output phase, input current; 29 frequencies from f0/16 to 8 f0 |
| Default noise | 0.10 dB gain, 1.0° phase, 0.15 dB current, plus a 1 mV floor for a 1 V drive |
| Default test cost | Gain 1, phase 1.5, current 2.5 (relative effort; our assumption; editable) |
| Stop rule | 95 % probability, or no test worth 0.02 bits, or budget used |
| Language model | None. Explanations are templates filled from computed numbers |

## Decision to note: input-current tests were added
The original brief specified measurements of the output voltage. That is not enough. The voltage response depends only
on the products LC and RC, so (R, L, C) and (R/k, L/k, kC) behave identically and most double faults cannot be told
apart, whatever the frequency. Input current depends on C separately and removes the tie. The planner therefore
chooses the kind of test as well as its frequency. `tests/test_inference.py` contains tests of both statements.

## Added in version 0.2 (25 December 2026)
- **Observability map:** which faults have an identical voltage response, and which test separates each open pair.
- **Repair planner:** chance that each replacement fixes the unit, with the predicted response afterwards.
- **Repair verification:** a new case on fresh readings that signs off the repair or finds what is still wrong.
- **Plan ahead preview:** likely results of the recommended test and what would follow each one.

## Added in version 0.3 (27 December 2026)
- **Open and short circuits**, one at a time. A break in R and a break in L are one explanation, because their readings are identical; the app asks for a continuity check.
- **Hospital equipment case**, simulated and fictional.
- **Beat the AI:** a person and the engine diagnose the same hidden unit under the same rules.
- **Your tools:** what each set of instruments can and cannot prove.
- **Service report** that a named technician must sign. Acceptance is refused unless the repair check has passed.
- **Real circuit check** for comparing bench readings with the simulation. No hardware data exists yet.
- **Guided demo** and a time calculator with editable assumptions.

## Out of scope for 0.3
Two severe faults together, a severe fault together with a drift, other circuit families, parasitic effects, continuous monitoring, predictive maintenance, language-model diagnosis, patient or disease data, and any certification of medical equipment.
