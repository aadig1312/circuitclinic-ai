# CircuitClinic AI

**Don't just guess the fault. Find the test that proves it.**

AI fault diagnosis for electronic circuits, shown on a simulated medical power supply. By NexForgeAI_26 for OpenVerse '26.

Different broken parts can cause the same symptom. CircuitClinic AI works out which test will prove the real cause, then helps plan the repair and checks that it
worked. **We diagnose equipment electronics, not diseases or patients.** The medical case is a simulated, fictional training unit.

![Home page](docs/images/home.png)

![Finding the fault](docs/images/find_the_fault.png)

## Start
- **Windows:** double-click `run_windows.bat`
- **Mac or Linux:** `sh run_mac_linux.sh`

You need Python 3.12 or newer. The first start downloads free libraries. Then press **Try it on a faulty power supply**.

## What you can do
- **Find the fault:** the main demo. A realistic medical power-supply filter with capacitor ageing. Diagnose, prove, repair and verify, or type in your own readings.
- **Guess or prove?** (new in Round 3): the same broken unit, repaired by guessing and by proof, side by side.
- **My own circuit** (new in Round 3, inside Find the fault): type in your own filter's design values.
- **Repair job card** (new in Round 3): download the cause, every reading, the repair and the check as one printable page.
- **Does it work?:** the evidence on one page.
- **Beat the AI:** you and the AI diagnose the same hidden fault.
- **Your tools:** which faults your instruments can prove, and which they never can.
- **Guided demo and Investigate** (under More tools): the basic filter, as a full case or with your own readings, up to a technician-signed service report.

## Results (simulation only)
**Medical power supply** (version 0.5), the same 480 hidden units for every strategy:

| | Adaptive | Best fixed list | Fixed sweep | Random |
|---|---|---|---|---|
| Average tests | **2.86** | 3.02 | 4.20 | 4.00 |
| Correctly confirmed | **96.7%** | 94.0% | 89.8% | 84.6% |

On circuits simulated in ngspice with effects the AI is not told about, field mode gives: 87.9% right, 1.5% wrong, 10.6% not sure, 0.0% flagged. Details: [medical supply model](docs/MEDICAL_SUPPLY_MODEL.md).

**Round 3 tests** (version 0.6), on fresh simulated units:

| 440 broken units | Guess and replace | CircuitClinic |
|---|---|---|
| Repaired at the first attempt | 52.7% | **97.5%** |
| Healthy parts renewed for nothing | 186 | **48** |
| Readings per unit, including the check | 1.0 | 5.2 |

The guesser is a simple computer rule, not a person. On 40 random filter circuits (480 units) the AI was 89.4% right, 1.0% wrong and 9.6% not sure.

**Basic RLC filter.** Average tests needed on the same 520 hidden units:

| Adaptive | Best fixed list | Fixed sweep | Random |
|---|---|---|---|
| **2.32** | 2.54 | 2.78 | 3.64 |

With a voltmeter only, 55 % of cases can be proven. Adding current tests raises that to 99 %. The repair check passed all 354 good repairs and none of 120 incomplete ones.
Method, error bars, noise tests and limits: [benchmark report](docs/BENCHMARK_REPORT.md). Version 0.2 results, for a different circuit and fewer fault types, are in `results/v0.2`.

## For developers
```
pip install -r requirements-dev.txt
python -m pytest                          # about 5 minutes
python scripts/run_benchmark.py           # about 25 minutes on 2 cores
python scripts/run_supply_benchmark.py    # about 31 minutes on 2 cores
python scripts/run_round3_benchmark.py    # about 4 minutes on 2 cores
python scripts/make_benchmark_report.py
```

## Documents
[Medical supply model](docs/MEDICAL_SUPPLY_MODEL.md) ·
[Specification](docs/PROJECT_SPECIFICATION.md) ·
[Architecture](docs/SYSTEM_ARCHITECTURE.md) ·
[Research and novelty](docs/RESEARCH_AND_NOVELTY.md) ·
[Progress](docs/IMPLEMENTATION_PROGRESS.md) ·
[Testing](docs/TESTING_REPORT.md) ·
[Benchmark](docs/BENCHMARK_REPORT.md) ·
[Deployment](docs/DEPLOYMENT_GUIDE.md) ·
[Demo script](docs/DEMO_SCRIPT.md) ·
[Real circuit guide](docs/REAL_CIRCUIT_GUIDE.md)

## Limits
Two filter circuits. The basic one has ideal parts; the medical supply model adds ESR, joint resistance and a load. Drifts in any combination, but only one open or short circuit at a time. Not tested on real hardware or real medical equipment. It never
certifies equipment as safe. The diagnosis uses probability and circuit equations, not a language model. An AI assistant (LLM) helped with coding, testing and documentation. The Round 3 features were drafted and tested with an external AI assistant, then added to this repository in the NexusCode Event IDE.
