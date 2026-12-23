# Limitations

- The original feature CSV is unavailable here. There are no verified real-feature model results.
- The graph-only checks use third-party class and edge files. Time steps inferred from component ordering are not confirmed against the original feature file.
- Synthetic tests validate code paths and leakage safeguards; synthetic scores are not benchmark results.
- Aggregated feature columns may use successor information. The full-feature comparison may not represent scoring at transaction creation time.
- Labels are treated as immediately available. Real investigations can have substantial delay.
- Precision@100 and recall@100 rank labelled test nodes only, not all transactions in a live queue.
- GNNs use full-batch training without neighbour sampling. Reported timing is a prior smoke measurement with random features, not production inference latency.
- Calibration and threshold selection use one validation period; temporal drift may invalidate them.
- No API, dashboard, persistence, Docker setup, GRU, graph-temporal fusion, or model explanation system is implemented.
- Model outputs are research signals for human review and are not proof of illicit activity.
