# Testing report

Version 0.6, run on 1 January 2027: **189 passed, 0 failed, 0 skipped** (about 5 minutes, Python 3.13, ngspice 42). Command: `python -m pytest`.

| Area | What is checked |
|---|---|
| Circuit | DC gain of 1; gain at resonance equals Q; −40 dB per decade slope; agreement with a linear nodal solver, a time-domain simulation and ngspice (to 1 part in a million) |
| Faults | Repeatable seeds; hidden truth not printed; samples respect limits; probability densities integrate to 1; noise matches its stated level |
| Diagnosis | Probabilities match brute force within 0.05; estimates match true values; stated confidence matches actual accuracy within 0.09; bad input rejected; impossible readings flagged |
| Ambiguity | With voltage tests only, the engine stays undecided on a chosen compound fault; with current allowed, it finds the right one |
| Planner | Information gain matches a direct calculation within 0.15 bits; useless and repeated tests score low; cost changes the ranking; choices change with evidence |
| Observability | Twin circuits have the same voltage curve; current readings fix all parts; current is shown to separate the demo rivals |
| Repair | Probabilities add up; only chosen parts change; good repair accepted and partial repair rejected |
| Open and short circuits | Behaviour matches hand-drawn equivalent circuits; shorted capacitor matches ngspice; all five types are found |
| Beat the AI | Both sides get the same unit, readings and rules; scoring checked |
| Service report | No approval without a named person, every statement and a passed repair check; new readings cancel an approval |
| Real circuit check | Recovers a circuit solved independently with winding and sense resistance |
| Medical supply | Response matches a nodal solver and ngspice; probabilities match brute force within 0.06; every cause found; incomplete repair caught; page workflow |
| Round 3 features | Own circuits diagnosed, repaired and verified; unsuitable designs explained; both sides of Guess or prove get the same unit; scoring; job card contents; both pages |
| Benchmark | Statistics checked on a hand-worked example |
| Application | All pages load; the demo reaches the right answer; the truth stays hidden; typed readings work; the report is complete |

## Problems found and fixed during development
- The first ambiguity test used an example whose rival explanations lay outside the modelled fault range, so the engine was right to be more certain than the test expected. The example was replaced; the engine was not changed.
- The first tuned baseline was too weak to be a fair opponent. It was replaced with a stronger one, which reduced our measured advantage.
- Probabilities were displayed as 100 %. They now read “>99.9%”.

- In version 0.3 one test failed because it expected the old demo's length. The test was updated for the new demo case.

## Known weaknesses
- If the real noise is four times higher than the engine was told, 13 % of cases in the benchmark ended in a confident wrong answer. Set the noise level correctly.
- For drifts of 7 to 13 %, which no explanation covers, 16 of 180 units were blamed on the wrong part or parts, and 66 were called healthy.
- Two severe faults together, or a severe fault with a drift, are not covered.
- Not tested: Windows, Mac, Streamlit Community Cloud, real hardware.
