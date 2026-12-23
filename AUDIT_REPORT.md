# Audit report (23 December 2026)

## Defects found in the first version and fixed

| Finding | Impact | Fix |
|---|---|---|
| Extra txIds in the class file were silently ignored | Corrupt input accepted | Both files must list the same IDs |
| ID, time-step and column types unchecked | Coerced or unclear failures | Integer, column and numeric checks |
| Self-loops and duplicate edges accepted | Altered message passing | Rejected |
| Scaler statistics in float32; only exact-zero std guarded | Numerical instability | float64 statistics, std floor |
| "local" silently equalled "all" on narrow inputs, including the test fixture | Comparison not actually tested | Require 165 columns; widen the fixture |
| GNN training forward pass included validation and test nodes | Training path was not isolated | Gradients use only the induced training subgraph |
| ECE used raw class-weighted probabilities only | Weak calibration evidence | Validation-fitted Platt scaling, two binnings, Brier baseline |
| Checkpoints lacked configuration, schema, split and threshold | Not reproducible | Self-describing checkpoints and predict() |
| Missing libraries were silently skipped | Models could vanish from results | Import failure is an error |
| Only logistic regression reload was tested | Little assurance | Reload all model types |
| Dependencies were unpinned | Not reproducible | Pin versions and use conda-forge CPU PyTorch |

The first handover said the libraries were unavailable, but installation had not been attempted.

## Checks recorded for real graph files

real_graph_check.json records checks using class and edge files from the third-party mirror shaoyuhsuvictor/elliptic-data-set:

- 203,769 nodes and 234,355 edges; 4,545 illicit, 42,019 licit and 157,205 unknown labels.
- No duplicate IDs or edges, self-loops, reciprocal edges or missing endpoints; the graph is acyclic.
- 49 weakly connected components, contiguous in file order.
- The edge file SHA-256 recorded there matches the LFS object ID referenced by git-disl/EllipticPlusPlus.
- Assigning component order as time step gives 29,894 labelled nodes in inferred steps 1–34 and 16,670 in inferred steps 35–49, matching the published totals.

These checks cover only labels and edges. They do not establish that component order is the original time-step column.

## Not verified

- The original feature CSV is not included, so its contents, integrity, time steps and real-data cross-step edge checks are unverified.
- No model has been trained or evaluated on real feature rows. Synthetic test metrics are not benchmarks.
- Third-party mirrors were used for the graph-only checks; use the official Kaggle files for results.

## Timing and open work

A full-graph CPU smoke timing with real edges and random features is recorded in the README. It is not production inference latency. There are no real results, neighbour sampling, hyperparameter search, production latency measurements or confidence intervals across time. XGBoost and logistic regression run once; seed variation is reported only for Isolation Forest and the GNNs.
