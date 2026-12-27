# Experiments

## Temporal and fusion experiments

The local-feature runs in artifacts/portfolio/advanced used three seeds and 20 epochs. Mean chronological test PR-AUC was 0.4194 for graph-only, 0.3881 for GRU with transaction features, and 0.5432 for full fusion. Local XGBoost scored 0.7726.

The summary in artifacts/portfolio/summary.json includes bootstrap intervals and disagreement diagnostics. Separate random and synthetic-shift diagnostics are in artifacts/diagnostics. They are excluded from the chronological benchmark.

## Chronological benchmark

The real Elliptic CSVs were evaluated using train steps 1–29, validation 30–34 and test 35–49. Test metrics use 16,670 labelled transactions, including 1,083 illicit labels. Unknown labels remain in the graph and are excluded from supervised loss and labelled metrics.

The current runs are in `artifacts/final_tabular/` and `artifacts/final_verification/`. Each folder contains results.json, score arrays and checkpoints with configuration, split, feature schema, hashes, package versions, threshold and calibration metadata. The data and artifacts are ignored by Git and must be supplied separately.

| Model | Features | Runs | Test PR-AUC mean ± population SD | ROC-AUC mean | F1 mean |
|---|---|---:|---:|---:|---:|
| logreg | all | 1 | 0.2083 ± 0.0000 | 0.8544 | 0.3144 |
| logreg | local | 1 | 0.2016 ± 0.0000 | 0.8442 | 0.3383 |
| xgboost | all | 3 | 0.7894 ± 0.0007 | 0.9237 | 0.7325 |
| xgboost | local | 3 | 0.7726 ± 0.0010 | 0.9164 | 0.7107 |
| gat | all | 3 | 0.3384 ± 0.0544 | 0.8377 | 0.4635 |
| gat | local | 3 | 0.2795 ± 0.0331 | 0.8328 | 0.3583 |
| graphsage | all | 3 | 0.4235 ± 0.0562 | 0.8710 | 0.4980 |
| graphsage | local | 3 | 0.4450 ± 0.0425 | 0.8684 | 0.6007 |
| iforest | all | 3 | 0.0370 ± 0.0006 | 0.1872 | 0.1220 |
| iforest | local | 3 | 0.0378 ± 0.0001 | 0.1780 | 0.1221 |

All means come from the saved real-data outputs. PR-AUC is average precision. Logistic Regression is deterministic and runs once per feature set. Other models use seeds 0–2. Isolation Forest outputs an anomaly score without a fraud probability. Thresholds and supervised probability calibration use validation labels only.

XGBoost leads on PR-AUC in this split. The all-feature results depend on unverified availability of the 72 aggregate columns. The first 93 local features form the more conservative comparison. Graph models use full induced-period graphs and assume the complete time-step graph is available at inference.

## Reproduce and verify

    python -m causal_graph.train --data data --out artifacts/final_tabular --seeds 3 --epochs 200 --models logreg xgboost
    python -m causal_graph.train --data data --out artifacts/final_verification --seeds 3 --epochs 200 --models graphsage gat iforest
    python -m scripts.verify_results --data data --run artifacts/final_tabular artifacts/final_verification --example --attention --unseen

Use fresh output directories to preserve existing runs. The verification script reloads checkpoints and recalculates the complete metric records. Local latency measurements are in `artifacts/final_latency.json` and the method is documented in `FINAL_VERIFICATION_REPORT.md`.

## Historical evidence and limitations

`artifacts/phase1_verified/` retains the earlier P0 run. Its graph training scored the full disconnected graph during checkpoint selection, although only validation labels selected the checkpoint. Use the corrected runs above for the stricter evaluation protocol.
