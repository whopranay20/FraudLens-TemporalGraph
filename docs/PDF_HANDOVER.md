# Specification handover

The baseline is the supplied CAUSAL-GRAPH Project Specification, included in this directory. The prototype evaluates suspicious Bitcoin transactions for human review. It makes no causal or bank-card performance claim.

## Definition of done

| Specification section 10 item | Status | Evidence and limitation |
|---|---|---|
| Dataset validation | Yes | causal_graph/data.py and docs/DATA_AUDIT.md document the real input checks. |
| Chronological split and leakage controls | Yes, with caveat | tests/test_pipeline.py and tests/test_temporal.py cover isolation. Aggregate feature timing remains unverified, so local-only results are more conservative. |
| Classical baseline save and reload | Yes | Saved runs and scripts/verify_results.py verified the checkpoints and metrics. |
| Graph and temporal implementations | Yes | causal_graph/models.py and causal_graph/temporal.py implement GraphSAGE, GAT, GRU and fusion. Full-batch graph processing is used. |
| Metrics from actual evaluation | Yes | reports/benchmarks contains saved metrics, confusion matrices, seeds and run metadata. |
| Fusion comparison | Yes | temporal_and_fusion.json and research_summary.json contain component comparisons. |
| Separate scores | Yes | API returns fraud probability, anomaly score and seed-disagreement proxy separately. The proxy is not calibrated uncertainty. |
| Model-linked explanations | Yes, bounded | SHAP for tabular models and local gradient sensitivity for graph models. Fusion history is held fixed. |
| API saved-model inference | Yes | tests/test_api.py exercises real saved models when local inputs are present. |
| Dashboard and states | Yes, local | The React build and local browser checks cover overview, inspection, graph and model comparisons. |
| Clean Docker Compose startup | Unverified | Dockerfile and compose.yaml exist. Docker was unavailable on the verification host. |
| Tests and known issues | Yes, with limits | TEST_REPORT.md records test results. PostgreSQL and clean container startup remain unverified. |
| Reproduction documentation | Yes, with limits | README.md, MODEL_BUNDLE.md and the technical guides cover setup and reproduction. Exact dataset release date remains unknown. |

## Handover map

- Source and history are in this repository. The supplied specification is in docs/CAUSAL_GRAPH_Project_Specification.pdf.
- Model checkpoints and score arrays are distributed separately in the private GitHub release bundle described in MODEL_BUNDLE.md.
- Reports and plots are in reports/benchmarks and reports/figures. Random and synthetic diagnostics remain separate from the chronological benchmark.
- Application instructions are in README.md and DEMO_GUIDE.md. The local default database is SQLite.
- ARCHITECTURE.md, METHODOLOGY.md, EXPERIMENTS.md, LIMITATIONS.md and LEARNING_GUIDE.md explain the implementation.

## Remaining work

Run Docker Compose on a host with Docker and verify PostgreSQL if that deployment is needed. Establish aggregate-feature timing and dataset release provenance before making stronger claims. Security-specific acceptance has not been assessed. No production deployment or regulatory compliance is claimed.
