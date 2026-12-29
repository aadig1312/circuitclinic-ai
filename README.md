# CircuitClinic AI

**Don't just identify the fault. Discover which test will prove it.**

AI fault diagnosis for electronic circuits, starting with hospital equipment. By NexForgeAI_26 for OpenVerse '26.

Different broken parts can cause the same symptom. CircuitClinic AI works out which test will prove the real cause, then helps plan the repair and checks that it
worked. **We diagnose equipment electronics, not diseases or patients.** The hospital case is a simulated, fictional training unit.

![Guided demo](docs/images/guided_demo.png)

## Start
- **Windows:** double-click `run_windows.bat`
- **Mac or Linux:** `sh run_mac_linux.sh`

You need Python 3.12 or newer. The first start downloads free libraries. Then press **Start the guided demo**.

## What you can do
- **Guided demo:** the whole story in about 90 seconds.
- **Find the fault:** the main demo. A realistic medical power-supply filter with capacitor ageing. Diagnose, prove, repair and verify, or type in your own readings.
- **Does it work?:** the evidence on one page.
- **Beat the AI:** you and the AI diagnose the same hidden fault.
- **Your tools:** which faults your instruments can prove, and which they never can.
- **Investigate:** a full case or your own readings, up to a technician-signed service report.

## Results (simulation only)
**Medical power supply** (version 0.5), the same 480 hidden units for every strategy:

| | Adaptive | Best fixed list | Fixed sweep | Random |
|---|---|---|---|---|
| Average tests | **2.86** | 3.02 | 4.20 | 4.00 |
| Correctly confirmed | **96.7%** | 94.0% | 89.8% | 84.6% |

On circuits simulated in ngspice with effects the AI is not told about, field mode gives: 87.9% right, 1.5% wrong, 10.6% not sure, 0.0% flagged. Details: [medical supply model](docs/MEDICAL_SUPPLY_MODEL.md).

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
certifies equipment as safe. No language model is used.
