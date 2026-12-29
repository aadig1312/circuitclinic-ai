# Research and novelty

Search date: 23 December 2026. This was a targeted web search, not a systematic review. For entries marked *abstract only*, we read
the abstract or search extract, not the full paper. Older model-based analog diagnosis work (1980s and 1990s) deserves a deeper look before any
academic claim.

## Comparison

| Work | Year | What it does | Limit relative to our goal | How ours differs |
|---|---|---|---|---|
| [CircuitSense](https://arxiv.org/abs/2509.22339) | 2025 | Benchmark of 8,006+ problems on visual circuit understanding for multimodal language models | Evaluates models; does not diagnose a faulty unit | We compute a diagnosis from numeric readings |
| [CIRCUIT](https://arxiv.org/abs/2502.07980) | 2025 | 510 question-answer pairs testing language models on analog circuits | Question answering only | Same as above |
| [SPARC](https://arxiv.org/abs/2606.20643) (*abstract only*) | 2026 | Language-model agents write and run simulations to answer circuit questions | No repeated measurements on a faulty unit described | Test choice and fault probabilities are calculated, with no language model |
| [SINA](https://arxiv.org/abs/2601.22114) | 2026 | Converts schematic images to netlists | No diagnosis | Could feed our tool with circuits later |
| [Proteus ProPilot](https://www.labcenter.com/whatsnew/9.1) | Version 9.1 | Commercial AI design assistant inside Proteus, with simulation-aware debugging | Assists with design; we found no published fault probabilities or information-based test choice | Focused on finding faults, with measured performance |
| [de Kleer and Williams, General Diagnostic Engine](https://doi.org/10.1016/0004-3702(87)90063-4) | 1987 | Diagnoses multiple faults and picks the next measurement by minimum entropy | Demonstrated on digital circuits | We apply the same principle to continuous analog values with noise and tolerance |
| [US patent 6,047,114](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/6047114) | 2000 | Builds an analog test decision tree from fault classification tables using entropy | Table-based tree prepared in advance | We recompute from live simulation after every reading. **Closest prior patent found** |
| [Liu, Nikolov and Ozev](https://asu.elsevierpure.com/en/publications/parametric-fault-diagnosis-for-analog-circuits-using-a-bayesian-f/) (*abstract only*) | 2006 | Bayesian diagnosis of parametric analog faults, with sensitivity-guided choice of test inputs | Abstract does not mention simultaneous faults or per-unit test choice | Compound faults; the next test depends on this unit's readings |
| [Entropy-based test-point selection, Starzyk et al.](https://link.springer.com/doi/10.1007/s10470-012-9987-4) (*cited in linked paper*) | 2004 | Chooses a compact set of test points for a fault dictionary | One set chosen in advance | Test choice adapts to each unit |
| [Test design for multiple soft faults](https://link.springer.com/article/10.1007/s10836-017-5650-4) | 2017 | Arranges tests offline so several drifted parameters can be solved for | Not adaptive | Sequential, with probabilities |
| [Yang et al., deep reinforcement learning for test points](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5338908) (*abstract only*) | 2026 | Learns cost-aware selection of test points | Needs training for a circuit; selects test nodes | No training; also chooses frequency and quantity |
| [Gradient-free method for multiple soft faults](https://www.nature.com/articles/s41598-026-71497-z) (*abstract only*) | 2026 | Finds multiple parameter solutions in linear analog circuits | Solves from given measurements | We choose the measurements |
| [Modern Bayesian Experimental Design](https://arxiv.org/abs/2302.14545) | 2023 | Review of the information-gain method we use | General theory | We apply it |

## What is not new
Bayesian fault diagnosis, entropy-based choice of the next test, multiple-fault diagnosis, sequential Monte Carlo and simulation-guided reasoning are all established.
The LC and RC identifiability limit is textbook algebra.

## The gap we address
The works we found cover parts of the problem. We did not find an openly available tool that does all of the following together:

1. treats single **and** compound analog faults as competing explanations with probabilities;
2. uses continuous, noisy readings and part tolerance;
3. recomputes the best next test for the unit on the bench, across **both the quantity measured and the frequency**, per unit cost;
4. says “cannot tell” when no available test would separate the remaining explanations.

Not finding one in a targeted search does not prove that none exists.

## Status of the contribution
**Implementation contribution:** a tested, reproducible tool, plus a controlled benchmark that isolates the effect of adaptive test choice.
**Not claimed:** a new algorithm or a scientifically established novel method. That would need a systematic review, more circuits, hardware tests and peer review.

Safe sentence for judges: *“The mathematics is established. What we built is a working tool that applies it to compound analog faults and shows, with measured
results, what adaptive testing gains.”*
