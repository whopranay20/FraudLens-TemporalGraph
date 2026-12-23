# Experiments

## P0 chronological benchmark

The real-data baseline was run with `python -m causal_graph.train --data data --out artifacts/phase1_verified --seeds 3 --epochs 200 --models logreg xgboost graphsage` in the `causal-graph` environment. The split is train steps 1–29, validation 30–34, test 35–49. Results use the 16,670 labelled test transactions (1,083 illicit, 15,587 licit); unknown labels remain in the graph and are excluded from supervised loss and labelled metrics. All feature and class/edge hashes, package versions, configuration, seeds, thresholds, calibration values, per-step metrics, and checkpoints are in the ignored local `artifacts/phase1_verified/` directory.

PR-AUC is the primary ranking metric. Values below are test means and population standard deviations across seeded runs. Logistic Regression is deterministic for a fixed split and config, so it is run once per feature set; its “± 0” is not a multi-seed uncertainty estimate.

| Model | Feature set | Seeds | PR-AUC | ROC-AUC | F1 |
|---|---|---:|---:|---:|---:|
| Logistic Regression | all 165 | 1 (seed 0) | 0.2083 ± 0.0000 | 0.8544 ± 0.0000 | 0.3144 ± 0.0000 |
| Logistic Regression | local 93 | 1 (seed 0) | 0.2016 ± 0.0000 | 0.8442 ± 0.0000 | 0.3383 ± 0.0000 |
| XGBoost | all 165 | 3 | 0.7894 ± 0.0007 | 0.9237 ± 0.0024 | 0.7325 ± 0.0285 |
| XGBoost | local 93 | 3 | 0.7726 ± 0.0010 | 0.9164 ± 0.0010 | 0.7107 ± 0.0129 |
| GraphSAGE | all 165 | 3 | 0.4235 ± 0.0562 | 0.8710 ± 0.0006 | 0.4980 ± 0.0171 |
| GraphSAGE | local 93 | 3 | 0.4450 ± 0.0425 | 0.8684 ± 0.0026 | 0.6007 ± 0.0203 |

The 0.8 XGBoost row-level and column-level sampling settings plus `random_state` make its three runs distinct. GraphSAGE uses seeds 0, 1, and 2, two SAGEConv layers, hidden width 64, dropout 0.3, Adam learning rate 0.01, weight decay 0.0005, weighted binary cross-entropy, and validation PR-AUC checkpoint selection for up to 200 epochs. Logistic Regression uses balanced class weights and max_iter 3000. Threshold and Platt calibrator are fitted on validation only. PR-AUC/ROC-AUC rank raw scores; thresholded metrics use the validation-selected threshold. Brier and ECE, pooled and per-step @K (K=100), confusion matrices, and the full per-step results are saved in `results.json`.

These are benchmark outputs from an executed run, not synthetic metrics. They do not establish that graph features improve detection: GraphSAGE trails XGBoost, and GraphSAGE all-feature PR-AUC is lower than its local-only result in this split. The aggregate feature semantics/timing are not proven by the anonymous CSV columns; treat “all” as a dataset-feature benchmark and “local” as the more conservative comparison until feature availability is verified. This is one chronological partition. It is not a random-split, unseen-node, or controlled-shift experiment.

## Other evidence

| Run | Data | Result status |
|---|---|---|
| Pipeline test run | Synthetic fixtures | 8 tests and 22 subtests passed; see `TEST_REPORT.md`. |
| Graph-only integrity check | Supplied Elliptic CSVs | Counts, labels, hashes, and graph checks are recorded in `docs/DATA_AUDIT.md`. |
| Earlier full-graph timing note | Real edges with random features | Not a model result or inference-latency measurement. |

## Reproducibility files

The `artifacts/phase1_verified/results.json` file records all per-run metrics and dataset metadata. Each `.pt`/`.joblib` checkpoint embeds configuration, feature schema, scaler values, split, input hashes, package versions, selected threshold, and calibrator. Score arrays are stored alongside checkpoints. The artifact directory is ignored by Git to keep large data and model files out of source control; regenerate it with the command above.
