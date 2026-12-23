# Limitations

- The exact source download date and release identifier are not present in the supplied archive, although file hashes and published counts are recorded.
- The anonymous feature file does not establish timing semantics for the 72 aggregate columns. All-feature results may include information unavailable at transaction arrival; use local-only results for the conservative comparison until this is resolved.
- The benchmark assumes scoring after a whole time-step graph is complete. It does not demonstrate online availability or latency.
- The chronological split is one chosen partition. No random-split diagnostic, controlled distribution shift, or separately designed unseen-node evaluation has been run.
- Logistic Regression was run once because it is deterministic. XGBoost and GraphSAGE each use three seeds; broader repeated-run uncertainty for Logistic Regression is not applicable, while three-seed estimates are still limited.
- Unknown-labelled nodes are excluded from supervised loss and labelled metrics. Precision@100 and recall@100 rank labelled test nodes only, not all transactions in a live review queue.
- Threshold and calibration are selected on one validation period; future drift can reduce their reliability. Calibration metrics are recorded, but no uncertainty or OOD flag has been implemented.
- Inference latency has not been measured. Existing CPU smoke timings used random features and are not production latency.
- GAT and Isolation Forest have code paths but no real-data benchmarks in this phase. GRU, graph-temporal fusion, SHAP and graph explanations, API, dashboard, persistence, and Docker remain unimplemented.
- This is predictive research software. A flagged transaction is a candidate for human review, not proof of illicit activity, and the project does not establish causality.
