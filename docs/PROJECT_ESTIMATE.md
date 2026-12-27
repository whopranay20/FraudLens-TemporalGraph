# CAUSAL-GRAPH — Project Analysis and Completion Estimate

**Estimate basis:** repository state at commit `86fbbf0`, the project overview and specification sections 1–5 supplied in chat, current project documentation, and the executed P0 benchmark.  
**Estimate type:** remaining effort for a research prototype and portfolio demonstration, not a production banking service.  
**Workday:** 8 hours.  
**Confidence:** medium-low until the complete PDF (especially sections 6 and 12), aggregate-feature timing, intended user flows, and deployment target are confirmed.

## 1. Executive estimate

The core chronological comparison is already implemented and run: Logistic Regression, XGBoost, and GraphSAGE, each with all features and local-only features. The remaining work includes real-data advanced models, full evaluation and shift experiments, evidence-linked explanations, an API, a dashboard, packaging, and handover.

| Measure | Estimate |
|---|---:|
| Remaining base effort | **306–458 person-hours** |
| Most likely base effort | **382 person-hours** |
| Planning contingency | **20% (about 76 hours)** |
| Realistic effort including buffer | **about 458 person-hours / 57 person-days** |
| Realistic one-developer duration | **about 58 working days (11.5 weeks)** |
| Realistic 3-developer duration | **about 25–32 working days (5–6.5 weeks)** |
| Realistic 5-developer duration | **about 18–25 working days (3.5–5 weeks)** |
| Original 24–48-hour target | **Not realistic for the complete stated scope** |

The 306–458 hour range is remaining effort from the current repository state. It does not charge again for the completed baseline model matrix or existing test suite. The upper range includes likely rework if the full PDF or an agreed product flow adds requirements.

| Final estimate metric | Estimate |
|---|---:|
| Total project phases in this plan | 16 |
| Feature groups in the feature breakdown | 14 (one is already complete) |
| Remaining base development effort | 306–458 hours; 382 likely |
| Working days, one developer, before buffer | 38–57 days; 48 likely |
| Minimum completion time, one developer | About 40–45 working days |
| Realistic completion time, one developer | About 58 working days |
| Maximum completion time, one developer | About 65–75 working days |
| Recommended team duration | 25–32 working days with 3 core developers; 18–25 with 5 developers |
| Remaining effort with contingency | About 458 hours (57 person-days) |
| Recommended team | 3 core developers plus fractional QA, UX/product, and DevOps support |
| Overall complexity | High |

## 2. Verified project state

### Demonstrably implemented

- Elliptic CSV loader with schema, ID, label, finite-value, edge, and cross-time-step checks in `causal_graph/data.py`.
- Chronological train/validation/test masks and train-period scaling. Unknown labels remain in the graph and are excluded from supervised metrics/loss.
- Logistic Regression, XGBoost, GraphSAGE, GAT, and Isolation Forest code paths in `causal_graph/train.py` and `causal_graph/models.py`.
- Validation-selected thresholds and Platt calibration, plus PR-AUC, ROC-AUC, thresholded metrics, confusion matrix, Brier/ECE, pooled and per-step @K, and per-step results in `causal_graph/metrics.py`.
- P0 real-data runs for all 165 and local 93 features: LR once per feature set; XGBoost and GraphSAGE with three seeds each. Results and checkpoints are present locally in ignored `artifacts/phase1_verified/` and summarized in `EXPERIMENTS.md`.
- Synthetic regression/checkpoint tests: last verified run was 8 tests and 22 subtests passing; see `TEST_REPORT.md`.
- Environment pins, Git repository, audit and methodology documents, and ignored local data/model artifacts.

### Partially implemented or not verified

- GAT and Isolation Forest have code, but no verified real-data benchmark run.
- GRU history encoding, graph-temporal fusion, controlled shift/OOD work, uncertainty flags, SHAP, and structured graph-evidence explanations are not implemented.
- No API, dashboard, persistence layer, Docker setup, deployment configuration, or inference-latency measurement is present.
- The supplied anonymous columns do not independently prove timing semantics for the 72 aggregate features. This constrains claims about all-feature transaction-time performance.
- Exact dataset download date/release identifier and specification PDF sections 6 and 12 are unavailable in the current evidence.

Repository evidence is summarized in `docs/REQUIREMENTS.md`, `ARCHITECTURE.md`, `METHODOLOGY.md`, `LIMITATIONS.md`, and `EXPERIMENTS.md`. The original component list (database, authentication, production launch) is broader than the stated local research-prototype requirements; this estimate includes only lightweight persistence and local-demo security unless scope is expanded.

## 3. Phase-wise effort estimate

Ranges are person-hours. “Likely” is the planning estimate; days are likely effort divided by eight, not elapsed calendar days. Phase rows allocate the total once. Feature estimates later are a second view of the same work and must not be added to this table.

| Phase | Tasks and subtasks | Hours (min / likely / max) | Likely days | Complexity | Main roles | Dependencies | Status |
|---|---|---:|---:|---|---|---|---|
| 1. Requirements & analysis | Obtain/confirm all PDF requirements; clarify aggregate feature timing, demo users, acceptance criteria, scope cuts | 8 / 10 / 12 | 1.25 | Medium | BA, ML lead | None | Partial; key terms supplied, PDF sections missing |
| 2. Project planning | WBS, acceptance checklist, experiment budget, milestones, ownership, risk tracking | 4 / 6 / 8 | 0.75 | Low | PM, ML lead | 1 | Partial |
| 3. Architecture & design | Model/data contracts, inference boundary, graph snapshot assumptions, artifact/version flow, service design | 8 / 10 / 12 | 1.25 | High | ML architect, backend lead | 1 | Partial; research pipeline exists |
| 4. UI/UX design | Review workflow, alert detail, score/probability/uncertainty separation, graph view, wireframes | 12 / 16 / 20 | 2 | Medium | UX, product, frontend | 1, 3 | Not started |
| 5. Database/persistence design | Decide whether SQLite is needed; model registry/metadata and optional saved investigations; migrations/schema only if justified | 8 / 12 / 16 | 1.5 | Medium | Backend, data engineer | 3, 4 | Not started; no DB is required for the ML pipeline |
| 6. Frontend development | React dashboard, filtering, prediction detail, loading/error states, model metadata, human-review wording | 32 / 40 / 48 | 5 | High | Frontend | 4, 8 | Not started |
| 7. Backend and ML development | Real-data GAT/IF; GRU; fusion; uncertainty/OOD; evaluation/shift runs; explanation evidence generation | 96 / 112 / 128 | 14 | Very high | ML engineers, data engineer | 1, 3, dataset timing decision | Partial; baseline complete, extensions pending |
| 8. API development & integration | FastAPI request/response schemas, load actual checkpoints, inference, health/model metadata, input validation | 20 / 26 / 32 | 3.25 | High | Backend, ML engineer | 3, 7 | Not started |
| 9. Third-party integrations | SHAP compatibility, plotting/graph-view support, dependency compatibility; no payment or external financial feed assumed | 8 / 12 / 16 | 1.5 | Medium | ML, frontend | 7, 8 | Not started |
| 10. Authentication & security | Local-demo threat review, trusted artifact handling, payload limits, CORS, no arbitrary pickle upload; auth only if exposed | 6 / 8 / 10 | 1 | Medium | Backend, security reviewer | 8, 5 | Not started; production authentication excluded |
| 11. Testing & QA | Model/evaluation regression tests, API integration, UI workflows, leakage and score-type checks, smoke tests | 40 / 48 / 56 | 6 | High | QA, ML, frontend, backend | 6–10 | Partial; synthetic pipeline tests exist |
| 12. Bug fixing & optimization | Resolve numerical/API/UI issues; profile model serving, batch sizes, graph rendering and startup | 16 / 20 / 24 | 2.5 | High | Whole team | 7–11 | Not started |
| 13. Deployment & configuration | Docker/Compose, environment config, health checks, reproducible local demo, artifact mount and runbook | 16 / 20 / 24 | 2.5 | Medium | DevOps, backend | 8, 10, 12 | Not started |
| 14. UAT | Walk through actual model outputs, user review flow, limitations, acceptance and fix triage | 8 / 10 / 12 | 1.25 | Medium | Product, user, QA | 11–13 | Not started |
| 15. Documentation & handover | Learning guide reconciliation, model cards/run records, API/demo docs, limitations, portfolio narrative | 16 / 20 / 24 | 2.5 | Medium | ML lead, technical writer | 7–14 | Partial; core docs exist, later features absent |
| 16. Launch & post-launch support | Demo release, monitored first use, issue buffer, reproducibility check and handover | 8 / 12 / 16 | 1.5 | Medium | Full team | 13–15 | Not started |
| **Total base effort** | **Phase estimates allocate remaining work once** | **306 / 382 / 458** | **47.75 likely** | **High overall** |  |  |  |

### Scope choices represented by this estimate

- No public cloud hosting or production SLA; the target is a local or portfolio demo.
- No account system is included unless the dashboard is exposed beyond a trusted local environment.
- Persistence is lightweight and optional; trained checkpoints and run JSON remain the system of record for reproducibility.
- No external banking, blockchain explorer, payment, or real-time market integration is required by supplied terms.
- React is retained because the specification asks for it. A simpler dashboard could save roughly 12–20 hours, but would need approval as a scope change.

## 4. Feature-wise remaining estimate

Hours include each feature’s implementation and its allocated tests. They are an alternative breakdown to the phase table, not additional effort. Frontend, backend, database, and API columns show where effort is expected; zero means no separate work is planned in that layer.

| Feature | Frontend h | Backend/ML h | Database h | API h | Testing h | Total h (min–max) | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| Requirements, data timing decision, architecture | 0 | 16–24 | 0 | 0 | 4–8 | 20–32 | Partial |
| P0 data pipeline + LR/XGBoost/GraphSAGE | 0 | 0 | 0 | 0 | 0 | 0 remaining | Complete and run |
| GAT and Isolation Forest real-data baseline | 0 | 8–12 | 0 | 0 | 4–8 | 12–20 | Code partial; benchmark pending |
| GRU temporal encoder and history construction | 0 | 20–28 | 0 | 0 | 8–12 | 28–40 | Missing |
| Graph-temporal fusion and ablations | 0 | 20–28 | 0 | 0 | 8–12 | 28–40 | Missing |
| Calibration, uncertainty and controlled shifts | 0 | 20–28 | 0 | 0 | 10–16 | 30–44 | Partial/missing |
| SHAP and evidence-linked graph explanations | 4–8 | 12–18 | 0 | 0 | 6–10 | 22–36 | Missing |
| FastAPI inference service | 0 | 8–12 | 0 | 12–18 | 8–12 | 28–42 | Missing |
| React review dashboard | 24–36 | 0 | 0 | 8–12 | 8–12 | 40–60 | Missing |
| Graph visualization | 10–16 | 4–8 | 0 | 4–6 | 4–6 | 22–36 | Missing |
| Lightweight persistence/model metadata | 0 | 4–8 | 8–12 | 0 | 4–8 | 16–28 | Missing |
| Security for local demonstration | 0 | 4–6 | 0 | 2–4 | 4–6 | 10–16 | Missing |
| Docker Compose and reproducible deployment | 0 | 8–12 | 0 | 0 | 4–8 | 12–20 | Missing |
| Final QA, docs, UAT and release | 0–4 | 4–8 | 0 | 0 | 22–34 | 26–46 | Partial |

The feature table spans a wider range because model/API/UI integration can move testing effort between rows. The phase total is the planning baseline; do not sum both tables.

## 5. Team and calendar-duration scenarios

Person-hours stay broadly similar as staffing changes. Calendar estimates account for specialist bottlenecks, integration, communication overhead, and sequential acceptance gates; adding developers does not divide the work linearly.

| Staffing | Practical team shape | Best case | Realistic | High-risk / max | Notes |
|---|---|---:|---:|---:|---|
| 1 developer | Senior full-stack ML engineer | 40–45 workdays | 55–60 workdays | 65–75 workdays | Full ownership; little parallelism; broad context switching |
| 2 developers | ML/backend + frontend/full-stack | 27–32 | 36–42 | 45–55 | API contract and model outputs must stabilize early |
| 3 developers | ML lead + ML/data engineer + frontend/backend engineer | 20–24 | 25–32 | 35–42 | Recommended minimum for parallel delivery; shared QA remains a constraint |
| 5 developers | 2 ML, 1 frontend, 1 backend, 1 QA/DevOps-capable engineer | 15–18 | 18–25 | 28–35 | Parallel work improves, but review and integration overhead rises |
| Full delivery team | 4–5 engineers plus fractional PM/BA, UX, QA and DevOps | 14–18 | 18–24 | 26–32 | Fastest sensible route without dropping acceptance gates |

Working days above are elapsed team working days, not person-days. For example, 458 hours is about 57 person-days; a team of three can shorten calendar time but cannot remove model runs, review, or integration dependencies.

## 6. Timeline and milestones

This is a realistic sequence for a 3-person core team, with some work in parallel. Dates are relative working weeks after scope decisions; milestones assume the data timing question is resolved or the aggregate feature set is explicitly caveated.

| Window | Work | Parallel opportunities | Gate / deliverable |
|---|---|---|---|
| Week 1 | Full requirements review; feature-time decision; architecture, UX sketch, API contract | UX can sketch while ML lead confirms data/model contracts | M1: signed scope, acceptance criteria, interface contract |
Weeks 2–3 | GAT/IF baselines; GRU data/sequence design and initial model; API skeleton; dashboard shell | Frontend can use contract fixtures while models run | M2: advanced-model implementations and first integration path |
Weeks 3–4 | GRU/fusion runs; multi-seed and per-step evaluation; calibration/shift experiments | Evaluation harness and UI components proceed in parallel | M3: valid saved outputs for model comparisons and shifts |
Weeks 4–5 | SHAP/graph evidence, uncertainty; real API integration; dashboard and graph view | Explanation and UI work can parallel after output schema freezes | M4: end-to-end demo on actual saved outputs |
Weeks 5–6 | Persistence choice, Docker, QA, performance fixes, docs and UAT | Docs and reproducibility scripts can run beside QA | M5: acceptance, handover, reproducible demo release |

**Critical path:** requirement/data timing decision → advanced model and output schema → evaluation/checkpoint format → API integration → dashboard integration → end-to-end QA → UAT/deployment. UI wireframes, docs scaffolding, and some API shell work can proceed in parallel. Training and evaluation must not be parallelized in a way that mixes test data into model selection.

## 7. Main risks and contingency

| Risk | Likelihood / impact | Schedule effect | Mitigation |
|---|---|---:|---|
| Aggregate feature availability remains unknown | High / high | 1–5 days, or invalidates full-feature claims | Confirm semantics or designate local-only as headline; preserve all-feature result as conditional |
| Temporal GRU definition is ambiguous because each transaction has one recorded step | High / high | 2–6 days | Freeze a causal per-step context definition using only features available through step t; prohibit label-derived context |
| Full PDF sections 6/12 reveal additional deliverables | Medium / high | 2–10+ days | Obtain full text before UI/deployment choices; estimate changes against acceptance criteria |
| CPU training/runtime and memory variability | Medium / medium-high | 1–5 days | Benchmark one configuration first, use deterministic subset only if reported as subset, record run metadata, preserve evaluation integrity |
| Calibration/threshold instability across later periods | High / medium | 2–5 days | Report by-step behavior and calibration drift; do not tune on test; expose low-confidence only after validation |
| Graph explanation complexity and faithfulness | Medium / high | 3–8 days | Keep explanations tied to actual features/neighbors; distinguish model evidence from causal claims |
| Model and UI/API contracts change during integration | Medium / medium | 2–6 days | Agree typed response schema early; include model/version/score-type fields and contract tests |
| Scope mismatch: portfolio prototype vs production expectations | Medium / high | 1–3+ weeks | Explicitly exclude public hosting, auth, SLA, and operational monitoring unless newly required |

The 20% contingency is approximately 76 hours on the 382-hour likely estimate. It covers normal integration defects, CPU variance, and small spec clarifications. It does not cover a new production-grade security/compliance scope or a changed research protocol; those require re-estimation.

## 8. Recommendations

1. Plan for **about 458 remaining person-hours including contingency**. With one developer, that is roughly 11–12 working weeks; with three well-matched developers, about 5–6.5 weeks; with a full team, around 4–5 weeks.
2. Protect the critical path: resolve aggregate feature timing and the temporal-context definition before claiming an improvement from graph/temporal models.
3. Start with GAT and Isolation Forest as bounded extensions, then implement the GRU context and fusion only after its causal input contract is fixed.
4. Freeze the model output schema before dashboard work. Keep fraud probability, anomaly score, and uncertainty separate; dashboard flags must say “review candidate.”
5. Use the saved model outputs as the API/dashboard source. Do not make UI breadth a reason to shorten the chronological evaluation, seed runs, or leakage tests.
6. Keep persistence minimal and local. Skip user authentication unless the demo is exposed to untrusted users; never accept arbitrary serialized model uploads.
7. Staff with a senior ML lead, an ML/data engineer, and a full-stack engineer; use QA and DevOps support part-time, plus a product/UX reviewer for workflow acceptance.

## 9. What remains to synthesize

From the verified repository, the P0 baseline is complete. The remaining project synthesis and delivery work is estimated at **306–458 engineering hours before contingency**, most likely **382 hours**, or **about 458 hours with buffer**. The largest pending blocks are advanced temporal/fusion experiments and evaluation (roughly 120–170 hours combined), API plus UI (roughly 70–100 hours), and QA/deployment/handover (roughly 90–130 hours). These are planning ranges, not measured commitments.

The estimate should be recalculated after receiving the full PDF sections 6 and 12 and deciding whether the intended deliverable is a local portfolio demo or a publicly deployed service.
