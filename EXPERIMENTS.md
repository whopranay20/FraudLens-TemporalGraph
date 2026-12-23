# Experiments

## Evidence currently available

| Run | Data | Split | Models | Seeds | Result status |
|---|---|---|---|---|---|
| Pipeline test run in this workspace | Synthetic fixture | 1–29 train, 30–34 validation, 35–49 test | Five implemented model families; one seed in the checkpoint test | 0 | 7 tests and 22 subtests passed; see TEST_REPORT.md |
| Graph-only integrity check | Third-party class and edge files | Component-order steps inferred | No models | N/A | Counts and hashes are recorded in real_graph_check.json |
| Full-graph timing note | Real edges with random features | Not an evaluation split | GraphSAGE and GAT | Not recorded | Prior timing only; not a model result |

## No benchmark table

No real-feature training run is recorded, so this project currently has no valid real-data PR-AUC, ROC-AUC, F1, calibration, or threshold result to publish. Do not put synthetic fixture metrics on a benchmark chart or CV as model performance.

## Reproducibility record for future runs

Each run should preserve the input CSV SHA-256 values, actual split boundaries, feature set, model configuration, random seed, package versions, validation-selected threshold, and test metrics. The training CLI writes these details in checkpoint metadata and artifacts/results.json. Record any departure from the documented chronological protocol here before comparing runs.
