# CAUSAL-GRAPH final verification

## A. Executive summary

**Verdict — PARTIALLY COMPLETE.** The checkout contains a working research pipeline for chronological Elliptic experiments. The temporal/fusion research and the application are incomplete. The full product cannot be started or demonstrated from this checkout.

**Acceptance inventory** — 91 assessed requirements, 37 PASS, 0 FAIL, 15 PARTIAL, 38 MISSING, 1 BLOCKED and 0 NOT TESTED. Recommended technologies such as MLflow are not counted as mandatory deliverables. No completion percentage is used to mask the missing core research and product scope.

This review covers the VS Code checkout at base commit `86fbbf0`, including the changes listed below. The previously supplied ZIP is a different revision. Its earlier clean-install findings are recorded separately in `COMPLIANCE_AUDIT.md` and are not evidence for this checkout. The full 10-page specification was read. Sections 3–8 and 10–13 define the assessed requirements. Section 9 is a suggested schedule and section 14 contains references.

The main blockers are missing GRU/fusion and explanations, missing API/UI/deployment, and unverified availability of the 72 aggregate features at prediction time. The conservative comparison uses the first 93 features and scores after the entire time-step graph is available. No production readiness or independent sign-off is claimed.

**Deployment readiness** — no application or Compose definition exists. **Research reproducibility** — saved runs can be reloaded and recalculated locally, subject to data provenance, package availability and the feature-timing caveat.

## B. Requirements verification matrix

Each row is one assessable requirement or closely linked acceptance group. PASS requires execution evidence appropriate to that row. PARTIAL means an implementation or evidence gap remains. FAIL means an implemented requirement failed its acceptance check. MISSING means no implementation was found. BLOCKED means the evidence cannot establish the requirement. NOT TESTED means code exists without execution evidence. These are checkout statuses, and do not transfer to the supplied ZIP.

Evidence keys used below

- **T** — `python -m pytest -q -p no:cacheprovider`, 10 passed, 24 subtests passed. Synthetic fixtures only.
- **D** — `causal_graph/data.py:load` on the supplied CSVs, including hashes and split checks.
- **B** — `scripts.verify_results` on `artifacts/phase1_verified` for LR and XGBoost, 8 checkpoints and full metric trees reproduced.
- **G** — corrected real-data run in `artifacts/final_verification`. See section C for execution and verification scope.
- **N** — source/file inventory found no implementation; no execution was possible.

| ID / requirement | Status | Source and test | Actual result / evidence | Gap and required action |
|---|---|---|---|---|
| D01 §3.1 load the three CSVs | PASS | `data.load`, D | 203,769 rows loaded | None |
| D02 §3.1 validate IDs, types, missing values and duplicates | PASS | `data.load`, D, T | Real load and eight malformed-input subtests passed | None |
| D03 §3.1 preserve directed edges and time | PASS | `data.load`, D, T | Endpoints mapped, cross-step edges rejected | None |
| D04 §3.1 unknown labels excluded from loss and metrics, retained as nodes | PASS | `data.load`, `models.train_gnn`, `metrics.evaluate`, D/T | Known-label masks; synthetic split and checkpoint tests passed | None |
| D05 §4 exact dataset source, version, date and hashes | PARTIAL | `docs/DATA_AUDIT.md`, D | Hashes match; supplied archive identified | Release and download date unknown; obtain provenance |
| D06 §4 verify dimensions and counts | PASS | `data.load`, D | 165 features after ID/step, 49 steps, 234,355 edges; label totals match | None |
| D07 §4 inspect label distribution by time | PASS | `COMPLIANCE_AUDIT.md`, D | Per-step counts recorded in prior audit; split counts reproduced | None |
| D08 §4 chronological train/validation/test | PASS | `data.load`, D/T | Steps 1–29 / 30–34 / 35–49, both classes in each | None |
| D09 §4 fit preprocessing on training only | PASS | `data.load`, T | Later-feature perturbation leaves scaler unchanged | None |
| D10 §4 prevent label and future-edge leakage | PASS | `data.load`, `models.train_gnn`, T | Cross-step rejection and train/test perturbation tests passed | Scoped to whole-step inference |
| D11 §4 prevent future-feature leakage | PARTIAL | `data.load`, `METHODOLOGY.md`, D | Anonymous aggregates have no timing provenance | Verify availability; use local-only for conservative claims |
| D12 §4 no test-driven tuning or thresholds | PASS | `models.train_gnn`, `metrics.evaluate`, T | Validation-only selection and calibration isolation tests passed | Historical graph run preceded stricter scoring boundary |
| D13 §4 inductive unseen-node evaluation and availability | PASS | `scripts.verify_results --unseen`, D/G | 67,504 test IDs, 0 overlap with 120,804 training graph IDs | Whole-step graph and features required at inference |
| D14 §4 controlled shifts with perturbation and OOD results | MISSING | N | No shift experiment found | Add separate seeded shift runs and OOD evaluation |
| M01 §3.2 train balanced Logistic Regression | PASS | `train.run`, B | Two real checkpoints and metrics reproduced | None |
| M02 §3.2 train imbalance-aware XGBoost | PASS | `train.run`, B | Six real checkpoints and metrics reproduced | None |
| M03 §3.2 Isolation Forest anomaly score | PASS | `train.run`, `models.predict`, G | Training uses earlier steps; score kept separate from probability | None |
| M04 §3.3 GraphSAGE message passing and inference | PASS | `models.GNN`, `models.train_gnn`, T/G | Two directed SAGEConv layers execute and reload | Sampling requirement tracked separately |
| M05 §3.3 sampled GraphSAGE neighbourhoods | PARTIAL | `models.train_gnn`, G | Full induced graph used; no neighbour sampler | Implement sampling or record accepted full-batch deviation |
| M06 §3.3 GAT attention message passing | PASS | `models.GNN`, T/G | GATConv trained and reloaded | Attention interpretation remains limited |
| M07 §3.3 document graph policy and configuration | PARTIAL | `models.GNN`, `train.run`, `METHODOLOGY.md` | Direction and dimensions recorded; GATConv uses library self-loop default | Record loop and full-batch policies explicitly per run |
| M08 §3.4 chronological GRU sequences and training | MISSING | N | No GRU implementation or checkpoint | Define feature-only past context, padding and truncation; train and test |
| M09 §3.4 prevent future temporal observations | MISSING | N | No sequence implementation to test | Add prefix-invariance regression test |
| M10 §3.5 graph–temporal fusion with weighted loss | MISSING | N | No fusion implementation | Build and validate component integration |
| M11 §3.5 compare fusion to components | MISSING | N | No ablation output | Run matched splits, seeds and feature sets |
| M12 §3.6 report calibrated probability | PASS | `metrics.evaluate`, `models.predict`, B/G | Platt fit on validation; Brier/ECE recalculated | Calibration can drift |
| M13 §3.6 separate anomaly and probability | PASS | `models.predict`, T/G | Isolation Forest returns score and no probability | None |
| M14 §3.6 estimate uncertainty and flag low confidence | MISSING | N | No uncertainty estimator or validation | Define and evaluate an uncertainty method |
| M15 §3.6 SHAP tabular explanations | MISSING | N | No attribution implementation | Add model-linked SHAP output and checks |
| M16 §3.6 graph evidence and influential features | MISSING | N | No neighbour explanation output | Return bounded, prediction-linked evidence |
| M17 §3.6 evidence-based investigation narrative | MISSING | N | No investigation output | Generate only from structured evidence |
| E01 §5 precision, recall, F1, threshold and confusion matrix | PASS | `metrics.evaluate`, B/G | Full trees recalculated from stored scores | Threshold maximizes validation F1 |
| E02 §5 PR-AUC and ROC-AUC | PASS | `metrics.evaluate`, B/G | Recalculated from labelled test scores | PR-AUC is average precision |
| E03 §5 precision/recall at K with population | PASS | `metrics.at_k`, B/G | K=100, labelled test population, pooled and per step | Live queue differs from labelled population |
| E04 §5 Brier and ECE with method and bins | PASS | `metrics.evaluate`, B/G | Raw and Platt; 10-bin width/count ECE | None |
| E05 §5 inference latency and hardware/method | PASS | `scripts/measure_latency.py`, `artifacts/final_latency.json` | Five timed repeats per model after warmup, including checkpoint load and preprocessing | Local CPU measurement only |
| E06 §5 LR versus XGBoost | PASS | `train.run`, B | Matched chronological runs for both feature sets | None |
| E07 §5 tabular versus GraphSAGE and GAT | PASS | `train.run`, B/G | Real-data results on same split | Use corrected GNN run |
| E08 §5 static graph versus temporal GRU | MISSING | N | No GRU result | Implement temporal baseline |
| E09 §5 graph-only, temporal-only, fusion ablation | MISSING | N | No fusion ablations | Run matched component experiments |
| E10 §5 chronological versus labelled random diagnostic | MISSING | N | No random diagnostic | Keep separate from headline benchmark |
| E11 §5 unseen nodes where valid | PASS | `scripts.verify_results --unseen`, G | All test nodes are unseen; comparison 6 equals the chronological test | No separate independent test population |
| E12 §5 controlled shift | MISSING | N | No perturbed benchmark | Report magnitude, seed, degradation and OOD detection separately |
| E13 §5 calibration and uncertainty comparison | PARTIAL | `metrics.evaluate`, B/G | Calibration measured; uncertainty absent | Add uncertainty evaluation |
| E14 §5 seeds, spread and run provenance | PASS | `train.run`, B/G | Three seeds for stochastic models; deterministic LR once; metadata and hashes saved | Three seeds give limited spread estimates |
| A01 §6 modular monolithic architecture | PARTIAL | `causal_graph/`, `ARCHITECTURE.md`, T | Data, model, metric and inference modules separated | API and frontend boundaries absent |
| A02 §6 GET /health | MISSING | N | No FastAPI application | Implement health and model availability |
| A03 §6 GET /api/v1/metrics | MISSING | N | No route | Serve saved metrics and split metadata |
| A04 §6 GET /api/v1/models | MISSING | N | No route | List saved model metadata |
| A05 §6 GET /api/v1/transactions/{id} | MISSING | N | No route | Return mapped transaction details |
| A06 §6 GET /api/v1/transactions/{id}/explain | MISSING | N | No route | Return actual model evidence |
| A07 §6 GET /api/v1/transactions/{id}/graph | MISSING | N | No route | Return bounded directed neighbourhood |
| A08 §6 POST /api/v1/predict | MISSING | N | Python prediction helper only | Serve saved model outputs with version and timestamp |
| A09 §6 POST /api/v1/investigate | MISSING | N | No route | Persist evidence-linked review record |
| A10 §§6, 8 PostgreSQL investigation persistence | MISSING | N | No database integration | Add records, reviewer decisions and timestamps |
| U01 §7 Overview page | MISSING | N | No frontend | Build from live API |
| U02 §7 Transaction Explorer | MISSING | N | No frontend | Display distinct model outputs |
| U03 §7 Graph Intelligence | MISSING | N | No frontend | Add bounded interactive graph |
| U04 §7 Model Laboratory | MISSING | N | No frontend | Display saved comparisons and metadata |
| U05 §7 Investigation page | MISSING | N | No frontend | Display evidence and review state |
| U06 §7 versions, loading, empty, error and unavailable states | MISSING | N | No UI interaction tests possible | Implement and exercise each state |
| Q01 §8 environment configuration example | MISSING | N | No environment example found | Provide non-secret configuration example |
| Q02 §8 API schemas, structured logs and useful errors | MISSING | N | No API schemas or routes | Implement and test request/response behavior |
| Q03 §8 bound graph responses and validate IDs | MISSING | N | No graph endpoint | Add limits and invalid-ID tests |
| Q04 §8 model metadata, split and feature schema | PASS | `train.run`, `models.save`, B/G | Reloaded metadata matches data and split | Names are positional; external schema ordering remains caller responsibility |
| Q05 §8 avoid committing data and large artefacts | PASS | `.gitignore`, Git file inventory | Data and checkpoints ignored and not tracked | Local artifacts require separate handover |
| Q06 §8 unit tests and API integration tests | PARTIAL | `tests/test_pipeline.py`, T | Pipeline tests pass, no API tests | Add integration tests with actual artifacts |
| Q07 §8 pinned dependencies and CPU/GPU notes | PARTIAL | `requirements.txt`, `environment.yml`, `README.md` | Pinned packages and CPU setup used locally | Transitive environment not locked; document tested platform |
| Q08 §8 reproducible Compose startup | MISSING | N | No Compose or Dockerfile found | Add and verify clean startup |
| Q09 §8 security-specific acceptance | BLOCKED | Scope boundary | No security assessment performed | Obtain separate qualified review |
| H01 §10 dataset and temporal controls | PASS | D, T | Real load and isolation tests passed | Feature timing caveat remains under D11 |
| H02 §10 classical baselines save and reload | PASS | B | Eight real checkpoints reproduced | None |
| H03 §10 graph and temporal models executable or evidence-based limits | PARTIAL | T/G | Graph models execute; no temporal model or measured temporal limitation | Document and implement feasible step-context GRU |
| H04 §10 all reported metrics from actual runs | PASS | B/G, `EXPERIMENTS.md` | Saved metrics trace to scores and checkpoints; historical GNN run labelled separately | Do not promote synthetic results |
| H05 §10 fusion compared with components | MISSING | N | No fusion result | Complete M10–M11 |
| H06 §10 separate probability, anomaly and uncertainty | PARTIAL | T/G | First two are separate; uncertainty absent | Complete M14 |
| H07 §10 explanations linked to actual evidence | MISSING | N | No explanation implementation | Complete M15–M17 |
| H08 §10 API serves saved predictions | MISSING | N | Python helper only | Complete A08 and integration tests |
| H09 §10 dashboard reads real API and handles errors | MISSING | N | No application | Complete U01–U06 |
| H10 §10 clean Compose startup | MISSING | N | No deployment definition | Complete Q08 |
| H11 §10 automated tests pass and failures documented | PASS | T, `TEST_REPORT.md` | Pipeline suite passes; limits documented | Product tests absent, see Q06 |
| H12 §10 reproduction instructions | PARTIAL | `README.md`, `METHODOLOGY.md`, B/G | Pipeline commands documented | Complete product and full research reproduction |
| H13 §11 source, pins, configuration example and Git history | PARTIAL | Git log, `requirements.txt`, `environment.yml` | Source and history exist; no configuration example | Add example after configuration design |
| H14 §11 checkpoints and training metadata | PASS | `models.save`, B/G | Checkpoints, schema, split and config reload | Supply ignored artifacts separately |
| H15 §11 metrics, confusion matrices, plots and ablations | PARTIAL | `results.json`, B/G | JSON metrics and matrices exist; plots and fusion ablations absent | Add plots and matched ablations |
| H16 §11 working API, React and Compose | MISSING | N | No application files | Complete product and clean-start test |
| H17 §11 five technical documents | PASS | `README.md`, `ARCHITECTURE.md`, `METHODOLOGY.md`, `EXPERIMENTS.md`, `LIMITATIONS.md` | Documents present and checked against executed pipeline | Keep scope limits current |
| H18 §§11–12 code-linked learning guide | PARTIAL | `LEARNING_GUIDE.md` | Explains splits, messages, imbalance and calibration | Add GAT, GRU, embeddings, graph sampling, shift and ablation detail |
| H19 §11 three-minute walkthrough | PARTIAL | `DEMO.md` | Command walkthrough exists | Add timed real graph, explanation and comparison demo |
| H20 §13 predictive, human-review and Bitcoin claims | PASS | `README.md`, `LIMITATIONS.md` | Review language and explicit bank-card limitation documented | Maintain scope |
| H21 §13 novelty and state-of-the-art claims supported | PASS | `README.md`, `EXPERIMENTS.md`, `LIMITATIONS.md` | No such performance or novelty claim in reviewed project documents | Maintain claim discipline |

## C. Model verification results

The fresh real-data training commands completed with exit 0

    python -m causal_graph.train --data data --out artifacts/final_tabular --seeds 3 --epochs 200 --models logreg xgboost
    python -m causal_graph.train --data data --out artifacts/final_verification --seeds 3 --epochs 200 --models graphsage gat iforest

The first run produced 8 checkpoints and the second produced 18. Logistic Regression is deterministic and was run once per feature set. Other models used seeds 0–2. All models used train steps 1–29, validation 30–34 and test 35–49. The all set contains 165 features and local contains the first 93. The exact configurations, split, data hashes, versions, thresholds, calibration and per-step results are in the corresponding checkpoint metadata and results.json files.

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

PR-AUC uses average precision. Isolation Forest scores are anomaly scores and have no calibrated fraud probability. Its F1 threshold is selected with validation labels. No fusion or temporal results exist. In this split XGBoost leads the tested models on PR-AUC. The full-feature comparison remains conditional on feature timing.

The command below exited 0 with “Verified 26 checkpoints and complete metric trees.”

    python -m scripts.verify_results --data data --run artifacts/final_tabular artifacts/final_verification --example --attention

It reloaded each checkpoint, compared all scores to the saved arrays at rtol 1e-5 and atol 1e-6, recalculated the complete metric trees, and checked hashes, split, threshold and calibrator. The GAT check verified nonnegative, normalized attention and isolated-step inference at step 35. The example transaction 54751137 at step 35 returned Logistic Regression raw score 0.1371408552, calibrated probability 0.0223041053 and review flag false. Isolation Forest returned anomaly score 0.4807844098, no probability and review flag true. These flags are model-specific review signals.

The additional command below found 67,504 test nodes and zero ID overlap with the 120,804 training graph nodes. All 16,670 labelled test nodes are unseen. Comparison 6 therefore uses the same chronological test population. Inference assumes the complete current-step features and graph are available.

    python -m scripts.verify_results --data data --run artifacts/final_tabular --models logreg --unseen --example

Local latency was measured with `python -m scripts.measure_latency` using one warmup and five timed checkpoint-load, preprocessing and prediction calls per model. On Windows 11, Intel64 Family 6 Model 186, 8 logical CPUs, OMP_NUM_THREADS=1, medians were LR 1.92 ms, XGBoost 8.54 ms and Isolation Forest 60.34 ms for one node. GraphSAGE 20.66 ms and GAT 20.10 ms used the 5,507-node step-35 graph. Graph construction and data loading are excluded. These are local helper timings, not service latency. Full samples are in `artifacts/final_latency.json`.

    python -m scripts.measure_latency --data data --out artifacts/final_latency.json --checkpoints artifacts/final_tabular/logreg_local_0.joblib artifacts/final_tabular/xgboost_local_0.joblib artifacts/final_verification/iforest_local_0.joblib artifacts/final_verification/graphsage_local_0.pt artifacts/final_verification/gat_local_0.pt

Result SHA-256

- final_tabular/results.json — DD892569D8E18A1BADA22B5ADB7A2A002884E5F767B7E17D3381ABE371425953
- final_verification/results.json — 33DEE11BCBDC1C9C2BD971A6BC09EBE3899E5A87BF4A5DE3465388DB443AE0E3

Source fingerprints for this run

- data.py — 398234F9363D0955FA895027DF0878A0FA776FC099F798C16162CBF6A6C8857D
- models.py — 8E8F36A321851987CD87609339F4E1E8FDEE5E007D91828DE5683A6540B192DF
- metrics.py — 23F27C61D73555D015B46E2A0B47C6FDE09CD6A41AEF45F364506D82E094C77C
- train.py — 5CA23B89E1C6A0E88C6BA486D23934FB4171060DCE91F54A6F1A3F358A1C5972
- scripts/verify_results.py — D49B0478B8633DCFD45E124A244C65E9224A7D33BC533187058675D0CBD0D054

The validation-only scoring correction is in models.py and regression tests are in tests/test_pipeline.py. The new verification script is read-only with respect to the saved runs.

## D. Data leakage assessment

The loader maps unknown to -1, creates known-label masks, and fits the scaler on training-period nodes only. Unknown nodes remain available for graph messages. Train, validation and test contain 2,871/23,510, 591/2,922 and 1,083/15,587 illicit/licit labels respectively. Tests check that changing later features leaves the scaler unchanged, that changing test features or labels leaves graph weights and earlier scores unchanged, and that test labels do not affect thresholds or calibration.

The loader rejects duplicate IDs, duplicate edges, missing endpoints, self-loops, non-finite features and cross-step edges. Graph messages follow the supplied direction. Training uses only the induced training graph. Each epoch now scores only the induced validation graph, including its unknown nodes. Full-graph inference happens after selection. The prior GraphSAGE benchmark scored the full disconnected graph at each epoch. Validation labels alone selected its checkpoint, and no direct test-label use in training was found. Nevertheless, that run is invalid for the stricter no-test-scoring-during-selection protocol. It is retained as historical evidence.

An entire time-step graph is assumed available at prediction time. The anonymous aggregate features have unverified timing and may contain information unavailable at transaction arrival. All-feature results therefore remain conditional. Local-only results are more conservative, although local-feature semantics also rely on the dataset literature. No GRU exists to test sequence leakage. The checkpoint interface checks feature width, not external column identity or order.

## E. API and dashboard results

No FastAPI routes, frontend or browser application were found. No HTTP requests, UI interactions or browser-console checks could be executed. The Python checkpoint helper is verified separately and does not establish API readiness. Transaction identification and model inference were checked directly in section C. API response, explanation and dashboard portions of the end-to-end workflow remain missing.

## F. Docker and deployment results

No Dockerfile or Compose definition exists in the inspected checkout. A clean application startup cannot be executed without those definitions. Deployment is **blocked by missing implementation**. No container health, networking or persistent service behavior was verified.

## G. Automated test results

From the project directory, with the project CPU interpreter and OMP_NUM_THREADS=1 and MKL_NUM_THREADS=1

- `python -m pytest -q -p no:cacheprovider` — exit 0, 10 passed, 24 subtests passed, 0 failed, 0 skipped, 0 errors, 31.10 seconds on the final run.
- Thirteen warnings came from upstream PyTorch and scikit-learn deprecations. Coverage was not measured.
- Fixtures are synthetic. Real-data model checks are separate from the unit suite.
- The suite covers loading, malformed input, splitting, scaler isolation, directed graph flow, checkpoint serialization and inference, validation-only scoring, threshold and calibration isolation, and model selection. It cannot cover absent temporal, fusion, API or UI components.

The supplied ZIP previously failed its clean-environment graph test at PyTorch import with `ImportError: cannot import name '_stop_profiler_collection'`. That is a different revision and environment. See `COMPLIANCE_AUDIT.md` for its commands and results.

The executed PowerShell commands from the checkout were

```powershell
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:PYTHONDONTWRITEBYTECODE='1'
..\causal-graph-env\python.exe -m pytest -q -p no:cacheprovider
..\causal-graph-env\python.exe -m causal_graph.train --data data --out artifacts\final_tabular --seeds 3 --epochs 200 --models logreg xgboost
..\causal-graph-env\python.exe -m causal_graph.train --data data --out artifacts\final_verification --seeds 3 --epochs 200 --models graphsage gat iforest
..\causal-graph-env\python.exe -m scripts.verify_results --data data --run artifacts\final_tabular artifacts\final_verification --example --attention
..\causal-graph-env\python.exe -m scripts.verify_results --data data --run artifacts\final_tabular --models logreg --unseen --example
..\causal-graph-env\python.exe -m scripts.measure_latency --data data --out artifacts\final_latency.json --checkpoints artifacts\final_tabular\logreg_local_0.joblib artifacts\final_tabular\xgboost_local_0.joblib artifacts\final_verification\iforest_local_0.joblib artifacts\final_verification\graphsage_local_0.pt artifacts\final_verification\gat_local_0.pt
```

Each command exited 0. An earlier verification of the historical tabular checkpoints also passed. The unseen-ID option was added after the full checkpoint verification and tested separately as shown.

## H. Documentation and handover assessment

The checkout has Git history, organized Python modules, pinned direct dependencies, a CPU environment definition and five technical documents. Local ignored artifacts contain checkpoints, score arrays and JSON metrics with configuration and hashes. They must be transferred separately for a usable handover. The source alone does not include the data or checkpoints.

The learning guide explains splitting, directed message passing, imbalance, ranking and calibration. It needs code-linked coverage of adjacency, degree, sampling, GraphSAGE and GAT internals, embeddings, GRU, distribution shift and ablation. The demo is a command walkthrough. A timed walkthrough of actual graph inspection and explanations is unavailable until those features exist. No recorded demo was found.

## I. Scientific integrity assessment

The system predicts review candidates from a Bitcoin transaction benchmark. It does not identify causal effects or prove wrongdoing. Results do not establish bank-card performance, production readiness, novelty or state-of-the-art performance. The project uses one chronological partition. Three seeds provide limited spread estimates, and deterministic Logistic Regression runs once. PR-AUC is implemented as average precision. Thresholds and calibration use validation labels; the test population is labelled nodes only. Unknown labels are not negatives.

Anomaly scores are not probabilities. Platt-calibrated supervised probabilities are reported separately, and uncertainty is unimplemented. Graph attention is not causal evidence. Full-feature timing, the source release date and the exact download date remain unverified. Prior smoke tests used synthetic features or labels and cannot establish benchmark quality.

## J. Outstanding issues

| Severity | Affected area | Root cause and corrective action | Verification required |
|---|---|---|---|
| HIGH | `causal_graph/`, `METHODOLOGY.md` | Aggregate feature timing is unknown. Obtain provenance or restrict claims to local features. | Availability evidence |
| HIGH | Temporal/fusion and evaluation | No sequence encoder, fusion or component experiments. Implement feature-only past context and matched ablations. | Prefix-invariance tests and real saved runs |
| HIGH | API, frontend, Compose | Product layer absent. Build from saved artifacts after model contracts are stable. | Clean startup, HTTP and browser interaction tests |
| HIGH | Explanations and uncertainty | No SHAP, graph evidence or uncertainty method. Add evidence-linked outputs and evaluate uncertainty. | Transaction-linked explanation tests and held-out uncertainty analysis |
| MEDIUM | Graph training and `models.py` | Full-batch neighbourhoods replace specified sampling. Document the trade-off or implement sampling. | Sampling or accepted deviation and matched checks |
| MEDIUM | Research reporting | No controlled shift, random diagnostic or plots. | Separate seeded outputs and plots |
| MEDIUM | Data handover | Exact dataset release and download date unavailable. | Provenance manifest with known and unknown fields |
| LOW | Learning and demo documents | Concept coverage and timed walkthrough incomplete. | Code-linked guide and reproducible three-minute demonstration |

No security-specific assessment was performed. That acceptance item remains blocked pending a separate qualified review.

## K. Final completion verdict

| Question | Answer and evidence |
|---|---|
| 1. Every requirement implemented? | No. Matrix B records missing product and research scope. |
| 2. Dataset loads and validates? | Yes for supplied CSVs. D and T cover real loading and malformed inputs. |
| 3. Chronological split and leakage controls verified? | Partly. D/T verify masks and isolation; feature timing is unresolved. |
| 4. All implemented models executable? | The five implemented model families execute in synthetic tests; real-run details are in C. |
| 5. Checkpoints saved and reloadable? | Yes for the verified model runs in C. |
| 6. All reported metrics backed by runs? | Saved benchmark metrics are checked in C; smoke outputs are labelled separately. |
| 7. Fusion evaluated against components? | No. No fusion implementation. |
| 8. Anomaly, probability and uncertainty separated? | Partly. The first two are distinct; uncertainty is absent. |
| 9. Explanations linked to predictions? | No. No explanation implementation. |
| 10. API uses saved artifacts? | No API exists. |
| 11. React displays real API data? | No frontend exists. |
| 12. Compose starts cleanly? | Blocked. No Compose definition exists. |
| 13. Automated tests pass? | Yes for the existing suite. G records the result. |
| 14. Complete handover available? | No. Product, temporal experiments and full demo are missing. |
| 15. Experiments reproducible? | Partly. Saved runs and hashes can be checked locally; feature timing and provenance remain limited. |
| 16. Scientific claims defensible? | Only the bounded predictive claims in I. |
| 17. Ready for demonstration? | A local research pipeline demonstration is possible; the specified application demo is unavailable. |
| 18. Ready for final submission? | No. The definition of done includes missing mandatory components. |

**PARTIALLY COMPLETE**

**FINAL DECISION — Is CAUSAL-GRAPH technically defensible, reproducible, and ready for final submission? NO.** The verified baseline supports a limited research demonstration. Missing fusion, explanations, uncertainty and the application prevent the required final handover.
