# System architecture

```mermaid
flowchart LR
  S[Fault scenario generator<br/>faults.py] -->|hidden unit| B[Simulated bench<br/>measurement.py]
  M[Your own readings] --> E
  B -->|noisy reading| E[Fault investigation engine<br/>inference.py]
  T[Circuit digital twin<br/>circuit.py] --> B
  T --> E
  E -->|probabilities and simulated circuits| P[Adaptive planner<br/>planner.py]
  P -->|next test| B
  E --> X[Explanations and report<br/>explain.py]
  P --> X
```

| File | Role |
|---|---|
| `circuitclinic/circuit.py` | Transfer function and input admittance |
| `circuitclinic/measurement.py` | Instruments: noise model, cost, candidate tests |
| `circuitclinic/faults.py` | Hypotheses, prior distributions, repeatable hidden units |
| `circuitclinic/inference.py` | Bayesian engine (sequential Monte Carlo) |
| `circuitclinic/planner.py` | Expected information gain per unit cost |
| `circuitclinic/investigation.py` | One case from start to verdict |
| `circuitclinic/observability.py` | Voltage twins and pair-by-pair separation |
| `circuitclinic/repair.py` | What-if repairs and verification |
| `circuitclinic/lookahead.py` | Preview of the next two tests |
| `circuitclinic/equipment.py` | Simulated hospital equipment case and the demo |
| `circuitclinic/supply.py` | Realistic medical power-supply filter: ESR, joints, load, repair |
| `circuitclinic/challenge.py` | Beat the AI: rules and scoring |
| `circuitclinic/service.py` | Service report and technician approval |
| `circuitclinic/validation.py` | Real readings against the simulation |
| `circuitclinic/explain.py` | Reasons, evidence tables, report |
| `circuitclinic/plots.py` | Charts |
| `circuitclinic/benchmark.py` | Strategies and statistics |
| `circuitclinic/spice.py` | Optional ngspice cross-check |
| `app.py`, `views/` | Streamlit application |

## Inference
Each hypothesis h has 1,000 particles. A particle is one set of log-multipliers for (R, L, C). A good part follows a
normal distribution truncated at its tolerance; a faulty part is uniform in log space over the fault range.

After each reading, weights are multiplied by the Gaussian likelihood. Large updates are split into smaller tempering
steps. When the effective sample size falls below 60 %, particles are resampled and moved by Metropolis-Hastings steps
with differential-evolution proposals, which target the posterior given all readings. The normalising constants give
p(reading | h, earlier readings), and Bayes' rule gives P(h). Hypotheses that are already far behind (by more than 25
in log probability) receive a cheaper estimate.

*Approximation:* proposals are drawn from the current particle cloud, so the moves satisfy detailed balance only
approximately. The brute-force comparison in the tests bounds the resulting error.

## Planner
EIG(d) = H[p(y|d)] − Σ P(h) H[p(y|h,d)], integrated on a 1,024-bin grid per candidate test, with the measurement noise
applied as a Gaussian blur. The winner has the highest EIG divided by cost. The planner looks one step ahead.

## Hidden truth
The scenario object leaves the truth out of its printed form. The engine and planner receive readings only. The app
shows the truth only after the user presses “Reveal the hidden fault”.

## Repeatability
The case number seeds the unit, each noise draw and the engine. SQLite was not needed: an investigation lives in the
browser session, and reports are downloaded as files.
