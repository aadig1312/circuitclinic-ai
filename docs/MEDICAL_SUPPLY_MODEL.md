# Medical power-supply model (version 0.5)

**Simulated training example. Values are invented. No real medical device was used or tested.**

## Why it was added
Versions up to 0.3 used ideal parts. Electrolytic capacitors, common in power supplies, age by losing capacitance while their internal
resistance (ESR) rises. An ideal-part model has no ESR, so it cannot represent that failure properly.

## Circuit
Input → joint and winding resistance (0.10 Ω) → choke (100 µH) → output. Across the output: a 100 µF capacitor in series with its ESR (0.20 Ω), and a 47 Ω load.
Resonance is 1.59 kHz. Assumed test set-up: unit removed, unpowered and discharged; small signal generator; input voltage measured at the filter's own input.

## Twelve explanations
| Group | Explanations |
|---|---|
| No fault | Healthy |
| One part | Bad joint, choke fault, aged capacitor |
| Several parts | The three pairs, and all three together |
| Total failure | Open series path, capacitor open, choke shorted, capacitor shorted |

| Part | Healthy range | Faulty range |
|---|---|---|
| Joint and winding | ±20 % | resistance 1.2 to 60 times higher |
| Choke | ±10 % | inductance 10 to 90 % of design (shorted turns) |
| Capacitor | capacitance ±20 %, ESR ±30 % | capacitance 12 to 100 % of design **and** ESR 1.3 to 20 times higher |

These ranges and the starting probabilities are assumptions, not failure statistics.

## How the engine changed
The Bayesian engine and planner no longer depend on one circuit. A new circuit supplies its response, its explanations and its fault ranges
(`circuitclinic/supply.py`). The basic RLC model still gives the same results as version 0.3.

## Checks
The response matches a separate nodal solver and ngspice to 1 part in a million. Probabilities match brute force within 0.06. See `tests/test_supply.py`.

## Limits
ESR is treated as constant with frequency. No leakage, choke saturation, probe loading or board resistance. Faults close to the healthy limit are hard to tell from a healthy part.
One total failure at a time. Simulation only.


## Why the ranges changed in 0.5
Version 0.4 assumed narrower faults. It handled wrong starting probabilities well, but gave confident wrong answers on faults outside those ranges. The wide ranges fix most of this,
at the cost of more tests. They were chosen after seeing the problem; the table below uses new units.

| Faults | Old narrow ranges | Wide ranges |
|---|---|---|
| Mild | 34.2% right, 65.0% wrong, 0.0% not sure, 0.8% flagged | 88.3% right, 8.3% wrong, 3.3% not sure, 0.0% flagged |
| Typical | 100.0% right, 0.0% wrong, 0.0% not sure, 0.0% flagged | 98.3% right, 0.0% wrong, 1.7% not sure, 0.0% flagged |
| Severe | 12.5% right, 56.7% wrong, 0.0% not sure, 30.8% flagged | 93.3% right, 0.0% wrong, 6.7% not sure, 0.0% flagged |

## Results
From `scripts/run_supply_benchmark.py` (seeded). 480 hidden units, 40 per explanation, drawn from the wide ranges, budget 8 tests. Not comparable with version 0.4, whose units were easier.

| Strategy | Correctly confirmed (95 % interval) | Confident but wrong | Undecided | Average tests |
|---|---|---|---|---|
| Adaptive (CircuitClinic) | 96.7% (94.7% to 97.9%) | 1.7% | 1.7% | 2.86 |
| Best fixed list (tuned offline) | 94.0% (91.5% to 95.8%) | 2.3% | 3.8% | 3.02 |
| Fixed frequency sweep | 89.8% (86.8% to 92.2%) | 1.7% | 8.5% | 4.20 |
| Random tests | 84.6% (81.1% to 87.5%) | 1.7% | 13.8% | 4.00 |
| Adaptive, voltmeter only | 76.0% (72.0% to 79.6%) | 1.5% | 22.5% | 3.79 |

**Noise** (engine told the real level, 240 units per cell; the tuned list was tuned at 1×)

| Strategy | 1× | 2× | 4× |
|---|---|---|---|
| Adaptive (CircuitClinic) | 97.5%, 2.80 tests | 94.2%, 3.23 tests | 86.2%, 3.81 tests |
| Best fixed list (tuned offline) | 94.2%, 2.99 tests | 89.2%, 3.63 tests | 78.3%, 4.31 tests |
| Fixed frequency sweep | 90.4%, 4.16 tests | 82.1%, 4.83 tests | 71.7%, 5.33 tests |
| Random tests | 84.6%, 3.97 tests | 73.3%, 4.65 tests | 62.5%, 5.14 tests |

**Starting probabilities** (240 units). Ours: 95.0% right, 3.3% wrong, 1.7% not sure, 0.0% flagged. All equal: 95.8% right, 2.9% wrong, 1.2% not sure, 0.0% flagged. True cause set 10× too rare: 84.2% right, 10.0% wrong, 5.8% not sure, 0.0% flagged. 100×: 65.8% right, 24.2% wrong, 10.0% not sure, 0.0% flagged.

**Blind bench** (`circuitclinic/blind_bench.py`, 480 units). Readings come from ngspice with choke core loss and winding capacitance, a ladder capacitor with lead inductance,
a load up to 5 % off and meter offsets. Standard: 89.2% right, 5.8% wrong, 4.6% not sure, 0.4% flagged. Field mode: 87.9% right, 1.5% wrong, 10.6% not sure, 0.0% flagged. Fixed sweep in field mode: 77.3% right, 0.2% wrong, 22.5% not sure, 0.0% flagged.
Field mode's allowance is the 68th percentile difference measured on 48 separate units of the same kind of bench, so a real bench may differ more.

**First guess against final answer** (480 units): exactly the right parts after one reading in 265, at the end in 469.

**Ageing** (160 units with an aged capacitor). With the ageing model: 93.1% right, 4.4% wrong, 2.5% not sure, 0.0% flagged. Without: 16.2% right, 35.0% wrong, 0.0% not sure, 48.8% flagged.

**Repair check:** 271 of 271 complete repairs passed; 0 of 100 deliberately incomplete repairs passed; the recommended repair missed a part in 4 of 275 units, of which 1 were passed.
