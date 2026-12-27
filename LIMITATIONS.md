# Limitations

- Elliptic is a Bitcoin transaction benchmark. Results do not establish bank-card performance, causality or wrongdoing.
- Exact dataset release and download date are unknown. Input hashes are recorded in docs/DATA_AUDIT.md.
- The 72 aggregate feature columns have unverified timing semantics. Local-only comparisons are more conservative.
- Predictions assume the complete current time-step graph and features are available. The GRU uses shared feature-only step summaries, not individual transaction histories.
- One chronological split is used. Random and synthetic-shift diagnostics are separate and do not establish real-world robustness.
- Three-seed probability disagreement is a proxy, not calibrated uncertainty. The review signal uses the validation distribution's 95th percentile as a heuristic cutoff. It does not guarantee low confidence or correctness.
- SHAP is provided for Logistic Regression and XGBoost. Graph responses include bounded observed neighbours and local logit-gradient times standardized-input sensitivity. Temporal context is held fixed for fusion explanations. Sensitivity is not causal attribution.
- Unknown labels are excluded from supervised loss and labelled metrics. Ranking at K uses labelled test nodes only.
- SQLite persistence and the local application were tested. PostgreSQL and clean Docker startup remain unverified. No production deployment is claimed.
