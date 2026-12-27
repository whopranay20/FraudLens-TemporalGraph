# CAUSAL-GRAPH refinement report

## Outcome

The local research prototype was refined and verified against the existing saved runs. It remains a research demonstration with explicit limitations. No new model training or public deployment was performed in this refinement.

## Changes

| Area | Evidence | Result |
|---|---|---|
| Graph evidence | causal_graph/explanations.py, causal_graph/api.py, tests/test_api.py | Target-logit sensitivity is computed from actual graph checkpoints. Fusion history is held fixed. |
| Tabular explanations | causal_graph/api.py, tests/test_api.py | Logistic Regression and XGBoost expose model-linked SHAP values. |
| Review signals | causal_graph/metrics.py, scripts/summarize_research.py, tests/test_disagreement.py | The disagreement cutoff is selected on validation predictions. Test error ranking uses the validation-selected probability threshold. |
| Persistence | causal_graph/api.py, tests/test_store.py | SQLite schema versioning and reopening existing records are covered. |
| Dashboard | frontend/src/main.tsx | Loading and error states, matching inspection and review state, keyboard graph selection and disagreement display were refined. |

## Verification

See TEST_REPORT.md for commands and outcomes. The saved benchmark checkpoints were reloaded and checked against their recorded metrics. A local browser displayed the fusion prediction, disagreement flag and model-linked graph sensitivity. The frontend production build passed.

## Remaining limits

- Disagreement is a three-seed proxy. Its validation percentile is a review heuristic and has no guarantee of identifying errors.
- Graph sensitivity is local to the model and does not explain the temporal branch or establish causality.
- The benchmark concerns Bitcoin transactions. It does not establish bank-card performance or production suitability.
- PostgreSQL and clean Docker Compose startup remain unverified on this host. No public deployment or remote synchronization was performed.
- Security-specific acceptance was not assessed. Independent review is required before any production claim.
- The original aggregate feature timing and exact dataset release date remain unverified.

## Reproduction

Use the environment and data instructions in README.md. Run the commands in TEST_REPORT.md from the project root, except the frontend build which runs in frontend. Local data and saved artifacts are excluded from Git and must be provided separately.
