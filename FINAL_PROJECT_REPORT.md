# CAUSAL-GRAPH final project report

For the latest refinements and verification, see REFINEMENT_REPORT.md. The historical results and work-item ledger below describe the earlier delivery checkpoint.

## 1. Project overview

CAUSAL-GRAPH is a predictive research prototype for Elliptic Bitcoin transaction review. It combines tabular baselines, graph models and a feature-only temporal GRU. The Python pipeline exports checkpoints, metrics and a canonical prediction table. FastAPI serves saved models to a React/TypeScript dashboard. SQLAlchemy stores review records in SQLite by default and supports a PostgreSQL URL.

## 2. Requirements verification

This ledger follows the merged IDs in docs/P1_P3_PLAN.md. The earlier detailed specification matrix remains in FINAL_VERIFICATION_REPORT.md and predates these additions. PASS means the evidence in this row supports the scoped requirement. PARTIAL and BLOCKED are excluded from completion.

| ID | Requirement | Status | Evidence | Remaining gap |
|---|---|---|---|---|
| DATA-01 | Data validation and split | PARTIAL | data.load; docs/DATA_AUDIT.md; real load | Hashes and counts verified, release/date unavailable |
| RUN-01 | Config-driven runner | PASS | experiments.run; portfolio.json; real run | Nine advanced checkpoints generated |
| OUT-01 | Canonical predictions | PASS | experiments.export_predictions; portfolio/predictions.csv.gz | ID, step, split, seed, scores and seed spread exported |
| MODEL-01 | GAT | PASS | models.train_gnn; final_verification; checkpoint verification | Six real runs reloaded |
| MODEL-02 | Isolation Forest | PASS | train.run; final_verification; checkpoint verification | Six real runs, anomaly scores separate |
| TEMP-01 | Temporal GRU | PASS | temporal.step_sequences and train_temporal; test_temporal | Three local-feature seeds; prefix invariance tested |
| FUSE-01 | Graph–temporal fusion and ablation | PASS | temporal.FusionNet; portfolio/advanced; verify_results | Three seeds per graph-only, temporal and full modes |
| SPLIT-02 | Random diagnostic | PASS | research_diagnostics; diagnostics/diagnostics.json | Three stratified LR splits, reported separately |
| EVAL-01 | Required comparisons | PARTIAL | portfolio/summary.json; diagnostics/diagnostics.json | Chronological, random and unseen comparisons available; shift and uncertainty scope limited |
| EVAL-02 | Metrics and intervals | PASS | metrics.evaluate; summarize_research; portfolio/summary.json | Per-step metrics, calibration and 200 bootstrap resamples |
| CAL-01 | Probability, anomaly and uncertainty | PARTIAL | api.Service; summarize_research | Seed disagreement and error AUC available; no validated low-confidence cutoff |
| SHIFT-01 | Controlled shift | PARTIAL | research_diagnostics; diagnostics/diagnostics.json | One LR feature perturbation and OOD score tested |
| LAT-01 | Latency | PASS | measure_latency; final_latency.json | Local load plus inference measurements recorded |
| EXPL-01 | Model-linked explanations | PARTIAL | api.explain; test_api | LR SHAP and bounded neighbours work; influential graph features not attributed |
| API-01 | FastAPI endpoints | PASS | api.create_app; test_api; browser | Saved models, metrics, graph and review routes exercised |
| UI-01 | Five dashboard pages | PARTIAL | frontend/src/main.tsx; npm build; browser | Navigation, inspection and comparison checked; automated browser suite absent |
| GRAPH-01 | Bounded directed graph | PASS | api.Service.graph; test_api; browser | One-hop limit enforced and graph displayed |
| DB-01 | Review persistence | PARTIAL | api.Store; test_api | SQLite create/read tested; PostgreSQL unverified |
| SEC-01 | Security-specific acceptance | BLOCKED | Separate review required | No security assessment performed |
| TRACK-01 | Experiment tracking | PARTIAL | results.json, manifest.json | Portable run metadata exists; MLflow integration absent |
| DEPLOY-01 | Compose clean startup | BLOCKED | Dockerfile; compose.yaml | Docker command unavailable on host |
| QA-01 | Automated and integrated testing | PARTIAL | pytest; npm build; test_api | Python and build pass; clean container and browser automation unverified |
| PERF-01 | Resource and latency profiling | PARTIAL | measure_latency; final_latency.json | Local timing measured; full resource profile absent |
| DOC-01 | Documentation and learning guide | PARTIAL | README, DEMO_GUIDE, LEARNING_GUIDE | Demo and commands documented; temporal code-level guide needs expansion |
| RELEASE-01 | Clean handover and release | BLOCKED | Git status; compose.yaml | No Git remote or verified container startup |
| PM-01 | Traceability and scope | PASS | This matrix; configs/portfolio.json | Evidence and remaining gaps recorded |

Counts across these 26 merged work items — 11 PARTIAL, 12 PASS, 3 BLOCKED. These are work-item counts and do not represent a percentage of every PDF acceptance criterion.

## 3. Development completion

The real chronological benchmark retains the earlier LR, XGBoost, GraphSAGE, GAT and Isolation Forest results. The new graph-only, GRU and fusion runs use local features, three seeds and 20 epochs. GRU sequences contain up to eight per-step feature means, left-padded with zeros. No labels enter the summaries. Every node in a step shares its context, assuming the whole step is available. Fusion combines graph, temporal and transaction features.

The separate random diagnostic trains Logistic Regression on stratified labelled-node splits. Those splits can include chronological test nodes and must never be used for headline model selection. The synthetic shift perturbs local_001 by one training standard deviation for 20% of test nodes with seed 42. Its results and OOD diagnostic are stored separately in artifacts/diagnostics. Chronological model selection and thresholds use validation data only.

## 4. Code quality

A concurrent first-request initialization caused SQLite table creation to race. A lock now serializes initialization. Temporal input arrays are copied before conversion to tensors. Regression tests check future-feature isolation. Full-batch graph processing remains a memory trade-off.

## 5. Testing

- python -m pytest -q -p no:cacheprovider — 13 passed, 27 subtests passed, 14 warnings in the final run.
- npm --prefix frontend run build — TypeScript and Vite build passed.
- python -m scripts.verify_results --data data --run artifacts/portfolio/advanced — 9 checkpoints and full metric trees verified.
- python -m causal_graph.experiments --config configs/portfolio.json — completed real-data training and export.
- python -m scripts.research_diagnostics --data data --checkpoint artifacts/final_tabular/logreg_local_0.joblib --out artifacts/diagnostics — completed.
- python -m scripts.summarize_research --data data --folders artifacts/final_tabular artifacts/final_verification artifacts/portfolio/advanced --output artifacts/portfolio/summary.json — completed.
- Browser verification confirmed overview, transaction inspection, graph navigation, model comparison and investigation page. SQLite review creation and SHAP were exercised in the API integration test.

The original 26 checkpoint verification and timing evidence are in FINAL_VERIFICATION_REPORT.md. The summary contains bootstrap intervals for AP of mean raw scores, which differ from mean per-seed AP. Uncertainty is between-seed probability standard deviation, a disagreement proxy.

## 6. Security

Security-specific assessment was not performed. No production security or compliance claim is made.

## 7. Deployment

Dockerfile and compose.yaml define a local demonstration build with persistent SQLite reviews. Docker was unavailable on this host, so clean startup and container health were not verified. PostgreSQL operation remains unverified. No public deployment was performed.

## 8. Demonstration

See DEMO_GUIDE.md for setup and the three-minute walkthrough. The local server was verified at http://127.0.0.1:8000 and stopped after testing.

## 9. GitHub

The checkout was on main at base commit 86fbbf0. No remote was configured. A push and remote verification could not be performed. The final local commit can be identified with git rev-parse HEAD.

## 10. Final completion verdict

**PARTIALLY COMPLETE.** The research pipeline and local application build work within the tested scope. Clean container startup, PostgreSQL verification, full graph attribution, a validated uncertainty cutoff, and independent security assessment remain outstanding. No production deployment or GitHub synchronization is claimed.
