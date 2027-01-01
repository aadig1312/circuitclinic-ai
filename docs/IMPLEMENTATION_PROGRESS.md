# Implementation progress

Last updated: 1 January 2027. Levels: Not started, In progress, Implemented, Tested (automated tests pass), Verified (also checked against an independent method or in a real browser).

| Milestone | Status | Evidence |
|---|---|---|
| M0 Setup | Verified | Clean install and start tested on Linux |
| M1 RLC simulation (Module 2) | Verified | Nodal analysis, time-domain simulation, ngspice |
| M2 Fault scenarios (Module 1) | Tested | `tests/test_faults.py` |
| M3 Diagnosis engine (Module 4) | Verified | Brute-force comparison with 2 million samples per explanation |
| M4 Adaptive planner (Module 3) | Verified | Direct Monte Carlo comparison |
| M5 Streamlit application | Verified | App tests, plus screenshots from a real browser |
| M6 Explanation and benchmark (Module 5) | Tested | `BENCHMARK_REPORT.md` |
| Observability map | Tested | `tests/test_features.py` |
| Repair planner and verification | Tested | `tests/test_features.py`, `results/benchmark.json` |
| Two-step planning | Tested, not adopted | No benefit measured; kept as a preview only |
| M7 ngspice | Verified | Used as a cross-check; the app does not need it |
| M8 Documents | Implemented | This folder |
| M8 Online deployment | Not started | Needs the owner's accounts; see `DEPLOYMENT_GUIDE.md` |
| Windows and Mac start scripts | Implemented | The Linux path was run; Windows and Mac have not been tried |
| Real circuit check page | Tested | Compared with an independent nodal solution; **no hardware readings yet** |
| Hardware validation | Not started | Needs a lab; see `REAL_CIRCUIT_GUIDE.md` |
| Open and short circuit faults | Verified | Hand-derived limits; shorted capacitor also checked in ngspice |
| Hospital equipment case, guided demo | Verified | `tests/test_v3.py`, browser check |
| Beat the AI | Tested | Fairness and scoring rules in `tests/test_v3.py` |
| Your tools | Tested | Results from `results/benchmark.json` |
| Service report with technician approval | Tested | Refuses approval without a name, all statements and a passed repair check |
| Guess or prove, own circuits, repair job card (0.6) | Tested | `tests/test_round3.py`, `results/round3.json` |
| Medical supply model with capacitor ageing (0.5) | Verified | `tests/test_supply.py`, ngspice, `results/supply_benchmark.json` |
