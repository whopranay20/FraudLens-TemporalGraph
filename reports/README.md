# Published experiment reports

The JSON files in benchmarks/ are copies of recorded local experiment outputs. They contain aggregate metrics, dataset hashes, split details and run metadata. The underlying transaction CSVs, prediction tables and model checkpoints are excluded from Git. Obtain the dataset separately and follow the reproduction instructions in the root README.

| Report | Scope |
|---|---|
| benchmarks/tabular.json | Chronological Logistic Regression and XGBoost runs |
| benchmarks/graph_and_anomaly.json | Chronological GraphSAGE, GAT and Isolation Forest runs |
| benchmarks/temporal_and_fusion.json | Local-feature graph-only, GRU and fusion runs |
| benchmarks/research_summary.json | Cross-seed summaries, bootstrap intervals and disagreement analysis |
| benchmarks/diagnostics.json | Separately labelled random-split and synthetic-shift diagnostics |
| benchmarks/manifest.json | Recorded portfolio run manifest |

Additional handover files include benchmarks/chronological_metrics.csv, benchmarks/model_manifest.json, benchmarks/model_bundle.json and figures/chronological_pr_auc.svg. The model bundle is a separate release asset.

Random and synthetic diagnostics are separate from the chronological benchmark. Older audit and planning documents describe their respective checkpoints and may predate the current implementation. See REFINEMENT_REPORT.md and TEST_REPORT.md for the latest verification and limitations.
