# CAUSAL-GRAPH (ML foundation)

Flags suspicious Bitcoin transactions for human review. This is a predictive research prototype and makes no causal claim. Executed P0 chronological benchmark results are summarized in [EXPERIMENTS.md](EXPERIMENTS.md); full run metadata and model files are generated under ignored `artifacts/phase1_verified/`.

## Data status

`docs/DATA_AUDIT.md` records checksums and integrity checks for the three supplied Elliptic CSVs staged in `data/`. The P0 benchmark uses their verified feature time-step column and reports that observed counts match the published totals. Exact download date and dataset release identifier were not available in the archive.

## Setup (Python 3.12, CPU)

Create the environment from conda-forge. The environment uses its CPU-only PyTorch package; requirements.txt contains the remaining pinned Python packages.

    conda env create -f environment.yml
    conda activate causal-graph

## Run

Place elliptic_txs_features.csv, elliptic_txs_classes.csv, and elliptic_txs_edgelist.csv in data/ (check the dataset licence).

    python -m pytest -q
    python -m causal_graph.train --data data

Check that `matches_published_counts` is true in the selected output folder's `results.json` before interpreting any output as an Elliptic run. Reproduce the verified P0 comparison with:

    python -m causal_graph.train --data data --out artifacts/phase1_verified --seeds 3 --epochs 200 --models logreg xgboost graphsage

Logistic Regression is deterministic and runs once per feature set. XGBoost and GraphSAGE run with seeds 0–2. The command trains all 165 features and the first 93 local features on the same chronological split.

## Timing and scope

A prior full-graph CPU smoke run with the real edge list and random features took about 1.2 seconds per GraphSAGE epoch and 1.0 second per GAT epoch on one CPU core, with about 1.2 GB peak memory. These timings are not real-data model results or production inference latency. Full GNN runs were estimated at roughly 45 minutes; allow 4 GB RAM.

Checkpoints can be loaded with causal_graph.models.predict(path, raw_features, edges). Only load trusted .joblib files.

Not built: GAT and Isolation Forest real-data benchmarks, GRU, fusion, SHAP and graph explanations, API, frontend, or Docker. Inference latency, unseen-node and controlled-shift experiments are not measured. Aggregate feature timing semantics are not verified, so full-feature results require that caveat. Per-transaction GRU histories are not present in this dataset.

## Project handover

- [Architecture](ARCHITECTURE.md) describes implemented data flow and boundaries.
- [Methodology](METHODOLOGY.md) documents the temporal protocol and leakage caveats.
- [Experiments](EXPERIMENTS.md) distinguishes verified smoke checks from missing benchmarks.
- [Limitations](LIMITATIONS.md) lists unsupported claims and deferred capabilities.
- [Learning guide](LEARNING_GUIDE.md) explains the implemented graph and evaluation concepts.
- [Demo walkthrough](DEMO.md) gives a reproducible local run sequence.
