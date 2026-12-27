# CAUSAL-GRAPH Compliance Audit

## Scope and evidence

The specification PDF, supplied ZIP and the VS Code checkout were examined separately. The ZIP contains eight entries, including two directory entries. Its source differs from the checkout at `86fbbf0`. The ZIP is the primary audit target. The checkout is included as a separate comparison because it contains additional code and local benchmark artifacts. Results from one target do not establish compliance for the other.

The complete 10-page PDF was read, including sections 1–14. Section 9 is a suggested schedule. The audit uses the requirements and definition of done in sections 3–8 and 10–13 as acceptance criteria. Section 14 contains suggested references.

| Input | SHA-256 |
|---|---|
| `Downloads/causal-graph.zip` | `5c820a260547aafcbde2529b0751914012bdd85c4500b010e5f22db56de7af35` |
| `CAUSAL_GRAPH_Project_Specification.pdf` | `0dbc1619b8b53c844ec4001f61de06882ec7471a61040dd6f9d4d0021ce78ca1` |
| Checkout `artifacts/phase1_verified/results.json` | `447585350396146b704df9ba4fba8506b38d7c6a2f2a9cc4f73c24b85a901410` |

`Z/` denotes a path inside the supplied ZIP. `W/` denotes the VS Code checkout. Line numbers refer to those respective files. The checkout had uncommitted documentation changes at audit start. The audit adds this report only. Existing README and audit statements were checked against source or execution where possible.

Each target receives one status per requirement. FULFILLED requires execution evidence, including real data where the requirement calls for it. UNVERIFIED means code exists without the required evidence. PARTIAL means some elements are missing. NOT STARTED means no implementation was found. BLOCKED identifies a concrete impediment. DEVIATES records a departure and its rationale. Security-specific assessment was outside this review and requires a qualified reviewer.

This is a fresh evidence review of the checkout and archive. The assistant participated in earlier checkout work, so formal independent sign-off would require a separate reviewer.

## Verification record

| Check | Observed outcome |
|---|---|
| Clean ZIP extraction and install | Extracted to an isolated temporary folder. `python -m venv audit-venv` followed by `audit-venv/Scripts/python.exe -m pip install --no-input --timeout 15 --retries 1 -r requirements.txt` completed. The unpinned ZIP resolved to Python 3.12, PyTorch 2.16.0, PyG 2.8.1 and XGBoost 3.5.0. This proves installation on this host only. |
| ZIP tests in clean environment | `python -m unittest discover -s tests -v` ran 3 tests. 2 passed, 1 errored, 0 skipped. `test_train_save_reload` failed at `import torch` with `ImportError: cannot import name '_stop_profiler_collection' from 'torch._C._autograd'`. The process exited 1. |
| ZIP tests in checkout environment | The same test command exited with Windows process status `-1066598273` during `test_train_save_reload`. Two preceding tests passed. The process ended before a unittest summary. The cause of this native exit was not established. |
| ZIP real-data run | `python -m causal_graph.train --data <checkout>/data --out zip-real-smoke --seeds 1 --epochs 1` stopped at the same PyTorch import error. It wrote `scaler.npz`, `logreg_all.joblib`, `xgboost_all.joblib` and `iforest_all_0.joblib` before failing. No final `results.json` or graph checkpoint was produced. This was a smoke run. |
| ZIP partial checkpoint reload | Loaded the three files produced by the audit run in the clean environment, recomputed validation thresholds and test metrics using `Z/causal_graph/train.py:evaluate`, and checked the saved scaler against a fresh load. Scaler matched. Test PR-AUC and F1 were Isolation Forest 0.036197 and 0.122014, Logistic Regression 0.207029 and 0.314551, XGBoost 0.789524 and 0.711487. These are audit-derived outputs, not completed ZIP benchmark results. |
| Checkout tests | `../causal-graph-env/python.exe -m pytest -q -p no:cacheprovider` returned `8 passed, 11 warnings, 22 subtests passed in 40.56s`. Zero failures or skips were reported. Tests use synthetic fixtures. Warnings came from dependency deprecations. |
| Checkout real-data smoke | `../causal-graph-env/python.exe -m causal_graph.train --data data --out <temporary audit folder>/workspace-smoke --seeds 1 --epochs 1 --models logreg xgboost graphsage` exited 0. It produced six checkpoints and `results.json`. Test PR-AUC all/local was LR 0.208/0.202, XGBoost 0.790/0.773 and GraphSAGE 0.216/0.171. The GraphSAGE smoke used one epoch. These values do not replace the saved 200-epoch benchmark. |
| Checkout benchmark reload | Loaded all 14 checkpoints in `W/artifacts/phase1_verified/`, compared predictions to each saved score array with `rtol=1e-5, atol=1e-6`, and recomputed test PR-AUC against `results.json`. All 14 score and metric comparisons passed. Input hashes matched the saved report. |
| Application startup | No API, frontend or Compose files were found in either target. Startup and endpoint checks could not be run. |

The temporary ZIP environment and audit outputs were created outside the checkout. The ZIP smoke failed before writing its final report. No application source was changed during the audit. The saved full benchmark belongs only to the checkout.

## P0 core

| ID and PDF section | Requirement | ZIP status | Checkout status | Evidence and gap |
|---|---|---|---|---|
| P0-01 §3.1 | Load and validate CSV types, IDs, duplicates and missing values | PARTIAL | FULFILLED | `Z/causal_graph/data.py:10–32` checks duplicate IDs and non-finite features, but counts duplicate edges without rejecting them and lacks integer checks. `W/causal_graph/data.py:20–56` validates types, alignment, endpoints, duplicate edges and self-loops. Checkout real load and malformed-input tests passed. |
| P0-02 §3.1 | Represent directed edges and preserve steps | FULFILLED | FULFILLED | Both loaders preserve source and target order and reject cross-step edges. Real loads succeeded. `Z/causal_graph/data.py:23–31`, `W/causal_graph/data.py:47–55`. |
| P0-03 §§3.1, 4 | Keep unknown labels out of supervised loss and labelled metrics | FULFILLED | FULFILLED | Both map unknown to -1 and mask known labels. ZIP reload evaluation and checkout real run used these masks. `Z/causal_graph/data.py:5–6,33–36`, `Z/causal_graph/train.py:16–23,49–52`, `W/causal_graph/data.py:7–8,59–65`. |
| P0-04 §4 | Record source, version, download date and hashes | PARTIAL | PARTIAL | Both loaders calculate hashes. `W/docs/DATA_AUDIT.md:3–7,24–30` records known provenance. Exact release and download date remain unknown. ZIP has no provenance manifest. |
| P0-05 §4 | Verify counts, imbalance and labels by step | PARTIAL | PARTIAL | Real data contained 203,769 nodes, 234,355 edges, 165 numeric features after ID/time and 49 steps. Labels were 4,545 illicit, 42,019 licit and 157,205 unknown. `Z/causal_graph/data.py:40–49` computes per-step counts but the run failed before saving its report. Checkout verifies totals, while the project report lacks the full per-step table. Audit counts appear below. |
| P0-06 §§3.1, 4 | Reproducible chronological partitions | FULFILLED | FULFILLED | Real loads used 1–29 train, 30–34 validation, 35–49 test. Labelled illicit/licit counts were 2,871/23,510, 591/2,922 and 1,083/15,587. `Z/causal_graph/data.py:33–40`, `W/causal_graph/data.py:57–68`. |
| P0-07 §4 | Prevent label, future-feature, future-edge and preprocessing leakage | PARTIAL | PARTIAL | Both fit scaling on training steps and reject cross-step edges. Checkout restricts GNN gradients to the training subgraph and passes test-period perturbation tests. ZIP runs the GNN on the full disconnected graph. The availability of aggregate features remains unverified in both. `Z/causal_graph/train.py:47–57`, `W/causal_graph/models.py:29–55`, `W/tests/test_pipeline.py:84–95`. |
| P0-08 §4 | Keep test labels out of tuning and threshold selection | FULFILLED | FULFILLED | Both select thresholds from validation labels. ZIP selects GNN epochs using validation AP. Checkout tests show changing test labels/features leaves GNN weights and earlier scores unchanged. `Z/causal_graph/train.py:16–20,55–63`, `W/causal_graph/metrics.py:34–47`, `W/tests/test_pipeline.py:84–95`. |
| P0-09 §3.2 | Logistic Regression baseline | FULFILLED | FULFILLED | Balanced weights in `Z/causal_graph/train.py:75–85` and `W/causal_graph/train.py:45–51`. Real-data saved models reloaded and scored in both targets. |
| P0-10 §3.2 | XGBoost with imbalance handling | FULFILLED | FULFILLED | Training-label class ratio weights positives in `Z/causal_graph/train.py:77–85` and `W/causal_graph/train.py:52–58`. Real-data checkpoints reloaded and scored. |
| P0-11 §3.3 | GraphSAGE training and inference | BLOCKED | DEVIATES | ZIP real run stopped at PyTorch import. Checkout trained and reloaded six real checkpoints. It uses full-batch neighbourhoods rather than sampled neighbours. This was feasible on the observed CPU run and is a reasonable prototype trade-off with higher memory use. `Z/causal_graph/train.py:36–65`, `W/causal_graph/models.py:13–57`. |
| P0-12 §3.3 | Document graph direction, loops, layers, dimensions, sampling and edges | PARTIAL | PARTIAL | ZIP defines two layers, width 64 and source-to-target edges in `Z/causal_graph/train.py:36–50`. Checkout records configuration and direction in `W/causal_graph/models.py:10–22` and `W/causal_graph/train.py:35–38`. Explicit self-loop policy and full-batch rationale need a complete run-level record. |
| P0-13 §5 | Precision, recall, F1, threshold, confusion, PR-AUC, ROC-AUC and @K | FULFILLED | FULFILLED | `Z/causal_graph/train.py:16–30` implements these for labelled test nodes with K up to 100. The audit recomputed ZIP tabular metrics. `W/causal_graph/metrics.py:24–43,53–56` adds explicit population and per-step @K. Checkout saved metrics reproduced on reload. |
| P0-14 §5 | Brier and ECE with method and bins | PARTIAL | FULFILLED | ZIP computes raw Brier and 10-bin equal-width ECE in `Z/causal_graph/train.py:25–29`. Checkout fits Platt on validation and reports raw and calibrated Brier/ECE with equal-width and equal-count bins in `W/causal_graph/metrics.py:44–52`; real saved results contain these fields. |
| P0-15 §5 | Inference latency with hardware, batch size and method | NOT STARTED | NOT STARTED | No latency measurement command or result was found. The README smoke timing concerns training with random features. |
| P0-16 §§10–11 | Save and reload models with matching predictions | PARTIAL | FULFILLED | ZIP saved and reloaded LR, XGBoost and IF during the audit. Graph reload was not reached and no shared inference loader exists. Checkout `W/causal_graph/models.py:59–88` reloaded all 14 real checkpoints with matching scores. |

## P1 advanced models and explanations

| ID and PDF section | Requirement | ZIP status | Checkout status | Evidence and gap |
|---|---|---|---|---|
| P1-01 §3.3 | GAT with documented attention and graph handling | BLOCKED | UNVERIFIED | ZIP `causal_graph/train.py:36–65` defines GAT, but PyTorch import failed. Checkout `causal_graph/models.py:10–22` has a GAT path and synthetic tests passed. No real-data GAT benchmark was saved. |
| P1-02 §3.2 | Isolation Forest as anomaly score | FULFILLED | UNVERIFIED | ZIP `causal_graph/train.py:87–89` fits on training-period features and scores anomalies separately. The audit reloaded the real checkpoint. Checkout `causal_graph/train.py:59–62` has the path and synthetic reload test, with no real benchmark. |
| P1-03 §3.4 | GRU sequences, history, padding, truncation and future isolation | NOT STARTED | NOT STARTED | Neither target contains a GRU. Each transaction has one step. A step-summary sequence would require a documented definition and tests. |
| P1-04 §3.5 | Graph, temporal and feature fusion with weighted loss and component comparison | NOT STARTED | NOT STARTED | No fusion model or ablation outputs were found. |
| P1-05 §3.6 | Separate probability, anomaly score and uncertainty, with low-confidence flags | PARTIAL | PARTIAL | ZIP separates IF scoring from probability metrics. Checkout `causal_graph/models.py:81–88` returns a calibrated probability when available and keeps IF separate. Neither produces uncertainty flags or validates their performance. |
| P1-06 §3.6 | SHAP for tabular models and graph evidence for graph models | NOT STARTED | NOT STARTED | No SHAP or neighbour evidence implementation was found. No explanation output was available to validate. |
| P1-07 §§2, 10 | Document omissions and compute limits | PARTIAL | PARTIAL | `Z/README.md:12–18` lists missing work. `W/LIMITATIONS.md:3–12` records gaps and timing limits. Advanced runs and measured resource limits remain unavailable. |

## P2 product demonstration

| ID and PDF section | Requirement | ZIP status | Checkout status | Evidence and gap |
|---|---|---|---|---|
| P2-01 §6 | GET `/health` | NOT STARTED | NOT STARTED | No API application or endpoint tests in either target. |
| P2-02 §6 | GET `/api/v1/metrics` | NOT STARTED | NOT STARTED | Saved checkout metrics exist, but no endpoint serves them. |
| P2-03 §6 | GET `/api/v1/models` | NOT STARTED | NOT STARTED | No model listing route exists. |
| P2-04 §6 | GET `/api/v1/transactions/{id}` | NOT STARTED | NOT STARTED | No transaction detail route exists. |
| P2-05 §6 | GET `/api/v1/transactions/{id}/explain` | NOT STARTED | NOT STARTED | No explanation route exists. |
| P2-06 §6 | GET `/api/v1/transactions/{id}/graph` | NOT STARTED | NOT STARTED | No bounded graph route exists. |
| P2-07 §6 | POST `/api/v1/predict` with saved model version and timestamp | NOT STARTED | NOT STARTED | Checkout has a Python `predict` function, but no HTTP endpoint. ZIP has no shared prediction loader. |
| P2-08 §6 | POST `/api/v1/investigate` from structured evidence | NOT STARTED | NOT STARTED | No investigation route or record creation exists. |
| P2-09 §§6, 8 | Pydantic schemas, useful errors, structured logs and bounded responses | NOT STARTED | NOT STARTED | No API schemas, HTTP error handling or graph response layer exists. |
| P2-10 §§6, 8 | PostgreSQL investigation records, decisions and timestamps | NOT STARTED | NOT STARTED | No persistence implementation or migrations found. |
| P2-11 §7 | Overview page | NOT STARTED | NOT STARTED | No frontend source found. |
| P2-12 §7 | Transaction Explorer page | NOT STARTED | NOT STARTED | No frontend source found. |
| P2-13 §7 | Graph Intelligence page with bounded directed view | NOT STARTED | NOT STARTED | No frontend source found. |
| P2-14 §7 | Model Laboratory page | NOT STARTED | NOT STARTED | No frontend source found. |
| P2-15 §7 | Investigation page with evidence and review status | NOT STARTED | NOT STARTED | No frontend source found. |
| P2-16 §7 | Live data, versions, loading, empty, error and unavailable states | NOT STARTED | NOT STARTED | No UI routes or state handling found. |
| P2-17 §§6, 8, 10 | Docker Compose clean startup | NOT STARTED | NOT STARTED | Neither target contains a Compose file. `docker compose up --build` was not run because the application definition is absent. |

## P3 research and reporting

| ID and PDF section | Requirement | ZIP status | Checkout status | Evidence and gap |
|---|---|---|---|---|
| P3-01 §5 comparison 1 | LR versus XGBoost | PARTIAL | FULFILLED | ZIP audit reloaded both all-feature models, but the run produced no comparison report. Checkout saved and reproduced both feature-set results in `W/artifacts/phase1_verified/results.json`. |
| P3-02 §5 comparison 2 | Tabular versus GraphSAGE and GAT | BLOCKED | PARTIAL | ZIP graph run was blocked by the PyTorch import error. Checkout verified GraphSAGE and tabular results, with no real GAT result. |
| P3-03 §5 comparison 3 | Static graph versus temporal GRU | NOT STARTED | NOT STARTED | GRU absent. |
| P3-04 §5 comparison 4 | Graph-only, temporal-only and full fusion | NOT STARTED | NOT STARTED | Fusion and ablations absent. |
| P3-05 §5 comparison 5 | Chronological versus labelled random diagnostic | NOT STARTED | NOT STARTED | Both use chronological splits. No random diagnostic found. |
| P3-06 §5 comparison 6 | Unseen-node evaluation where valid | NOT STARTED | PARTIAL | Checkout trains on a time-induced subgraph and scores later nodes. No explicit ID overlap audit or separate unseen-node interpretation was reported. Any equivalence to the chronological test requires documenting inference availability. |
| P3-07 §5 comparison 7 | Controlled distribution shift | NOT STARTED | NOT STARTED | No perturbation configuration or shifted result set found. |
| P3-08 §5 comparison 8 | Calibration and uncertainty performance | PARTIAL | PARTIAL | ZIP reports raw calibration metrics. Checkout reports validation-fitted Platt and Brier/ECE, with no uncertainty flags or evaluation. `W/causal_graph/metrics.py:44–52`. |
| P3-09 §5 | Multiple seeds, spread and traceable run settings | PARTIAL | PARTIAL | ZIP code loops seeds for GNN and IF, but the real run failed and no summary was saved. Checkout saved three seeds for XGBoost and GraphSAGE with config, hashes, split and versions. Advanced models lack real runs. `W/causal_graph/train.py:32–38,52–73`. |
| P3-10 §§5, 11 | Machine-readable metrics, plots and ablations | PARTIAL | PARTIAL | ZIP writes JSON only on successful completion, which did not occur in the audit run. Checkout has JSON and score arrays. No plots or fusion ablation outputs were found. |
| P3-11 §6 | MLflow experiment tracking | NOT STARTED | NOT STARTED | No MLflow integration found. The PDF lists MLflow in its recommended stack. |

## Cross-cutting handover and integrity

| ID and PDF section | Requirement | ZIP status | Checkout status | Evidence and gap |
|---|---|---|---|---|
| X-01 §§6, 11 | Organised source, pinned dependencies, configuration example and Git history | PARTIAL | PARTIAL | ZIP has unpinned `requirements.txt` and no Git history or configuration example. Checkout has Git history and pinned Python dependencies in `W/environment.yml:1–9` and `W/requirements.txt:1–8`. A configuration example was not found. |
| X-02 §8 | Environment configuration and security review | BLOCKED | BLOCKED | Security-specific assessment requires a qualified reviewer. This audit makes no security compliance claim. |
| X-03 §8 | Keep large datasets and model artifacts out of source control | PARTIAL | FULFILLED | ZIP `.gitignore` exists but no Git history was supplied. Checkout `.gitignore:1–9` excludes data and artifacts, and `git ls-files` showed no dataset CSV or model checkpoints. |
| X-04 §8 | Unit and integration tests, CPU/GPU notes | PARTIAL | PARTIAL | ZIP clean tests had one error and no API tests. Checkout 8 tests and 22 subtests passed, covering synthetic preprocessing and inference. No API integration tests exist. `W/tests/test_pipeline.py:33–119`, `W/README.md:9–31`. |
| X-05 §§10–11 | Reproducible model and experiment handover | PARTIAL | PARTIAL | ZIP real run failed before final results. Checkout local artifacts contain checkpoints and run metadata, but are ignored and must be supplied separately for handover. Product and advanced outputs are missing. |
| X-06 §11 | README, architecture, methodology, experiments and limitations | PARTIAL | PARTIAL | ZIP has only README among these documents. Checkout has all five, with P0 evidence and stated limits. The full advanced and product handover remains incomplete. |
| X-07 §§11–12 | Learning guide covering graph theory, GraphSAGE, GAT, GRU, embeddings, imbalance, shift, calibration and ablation | NOT STARTED | PARTIAL | ZIP has no guide. `W/LEARNING_GUIDE.md:3–21` covers temporal splitting, message passing, imbalance and calibration. GAT, GRU, embeddings, shift and ablations need fuller explanations. |
| X-08 §11 | Three-minute walkthrough of actual inference, graph evidence and comparison | NOT STARTED | PARTIAL | ZIP has no demo. `W/DEMO.md:5–13` is a command walkthrough and lacks the specified timed product demonstration. |
| X-09 §13 | Predictive claims, human review and dataset limitations | PARTIAL | PARTIAL | Both READMEs describe review candidates and avoid causal claims. Checkout `W/LIMITATIONS.md:12` reinforces this. An explicit limitation on transferring Elliptic results to bank-card fraud was not found. |

## Data audit appendix

The checkout loader was executed on the supplied CSVs. The following counts are from the loaded labels and time steps. Unknown is a separate class. The audit did not infer a download date from file timestamps.

| Step | Illicit | Licit | Unknown | Step | Illicit | Licit | Unknown |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 17 | 2130 | 5733 | 26 | 96 | 421 | 2006 |
| 2 | 18 | 1099 | 3427 | 27 | 24 | 182 | 883 |
| 3 | 11 | 1268 | 5342 | 28 | 85 | 199 | 1369 |
| 4 | 30 | 1410 | 4253 | 29 | 329 | 845 | 3101 |
| 5 | 8 | 1874 | 4921 | 30 | 83 | 441 | 1959 |
| 6 | 5 | 480 | 3843 | 31 | 106 | 604 | 2106 |
| 7 | 102 | 1101 | 4845 | 32 | 342 | 981 | 3202 |
| 8 | 67 | 1098 | 3292 | 33 | 23 | 418 | 2710 |
| 9 | 248 | 530 | 4218 | 34 | 37 | 478 | 1971 |
| 10 | 18 | 954 | 5755 | 35 | 182 | 1159 | 4166 |
| 11 | 131 | 565 | 3600 | 36 | 33 | 1675 | 4685 |
| 12 | 16 | 490 | 1541 | 37 | 40 | 458 | 2808 |
| 13 | 291 | 518 | 3719 | 38 | 111 | 645 | 2135 |
| 14 | 43 | 374 | 1605 | 39 | 81 | 1102 | 1577 |
| 15 | 147 | 471 | 3021 | 40 | 112 | 1099 | 3270 |
| 16 | 128 | 402 | 2445 | 41 | 116 | 1016 | 4210 |
| 17 | 99 | 712 | 2574 | 42 | 239 | 1915 | 4986 |
| 18 | 52 | 337 | 1587 | 43 | 24 | 1346 | 3693 |
| 19 | 80 | 665 | 2761 | 44 | 24 | 1567 | 3384 |
| 20 | 260 | 640 | 3391 | 45 | 5 | 1216 | 4377 |
| 21 | 100 | 541 | 2896 | 46 | 2 | 710 | 2807 |
| 22 | 158 | 1605 | 4131 | 47 | 22 | 824 | 4275 |
| 23 | 53 | 1134 | 2978 | 48 | 36 | 435 | 2483 |
| 24 | 137 | 989 | 3466 | 49 | 56 | 420 | 1978 |
| 25 | 118 | 476 | 1720 |  |  |  |  |

The loader computed the following SHA-256 values and matched them to the checkout benchmark metadata.

| CSV | SHA-256 |
|---|---|
| `elliptic_txs_features.csv` | `fd7f83573443c9e302e371d3f110e3b6224160f5d1ed8a287757936127800ff0` |
| `elliptic_txs_classes.csv` | `93e2e7b2405c735ba752bf6ba06b947561deddd1f5a8fc91e46f6a4c0e439493` |
| `elliptic_txs_edgelist.csv` | `a35053ba68a98e4382cae2ba65b9d9e36b23b6439e02dff084971b1b72a5156e` |

## Overall conclusion

The supplied ZIP does not meet the P0 end-to-end gate on this host. Its clean install succeeded, but the PyTorch import failure prevented graph training and final report generation. The separate checkout has a verified chronological baseline and reloadable checkpoints. Its full-batch GraphSAGE and unresolved aggregate feature timing limit the claims it supports. Neither target satisfies the advanced temporal/fusion, product or complete research handover requirements. The system remains a Bitcoin research prototype for human review. No evidence here establishes causal effects, bank-card fraud performance or production readiness.
