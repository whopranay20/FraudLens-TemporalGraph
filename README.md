# CAUSAL-GRAPH (ML foundation)

Flags suspicious Bitcoin transactions for human review. This is a research prototype and makes no causal claim. **No real-data model results are included.**

## Data status

real_graph_check.json records checks on class and edge files from a third-party mirror: published label and edge totals, graph integrity, and an edge-file SHA-256 match to the Elliptic++ reference. The 49 component groups and their step assignments are inferred from file order; they are not verified against the original feature file's time-step column.

The feature CSV is not included. The tests use synthetic data, and the reported graph timing uses random features. Use the three original Elliptic CSVs from the official Kaggle dataset for model results. Do not substitute an Elliptic++ extension file unless its schema and time-step column have been verified against the loader's expected format.

## Setup (Python 3.12, CPU)

Create the environment from conda-forge. The environment uses its CPU-only PyTorch package; requirements.txt contains the remaining pinned Python packages.

    conda env create -f environment.yml
    conda activate causal-graph

## Run

Place elliptic_txs_features.csv, elliptic_txs_classes.csv, and elliptic_txs_edgelist.csv in data/ (check the dataset licence).

    python -m pytest -q
    python -m causal_graph.train --data data

Check that matches_published_counts is true in artifacts/results.json before interpreting any output as an Elliptic run.

## Timing and scope

A prior full-graph CPU smoke run with the real edge list and random features took about 1.2 seconds per GraphSAGE epoch and 1.0 second per GAT epoch on one CPU core, with about 1.2 GB peak memory. These timings are not real-data model results or production inference latency. Full GNN runs were estimated at roughly 45 minutes; allow 4 GB RAM.

Checkpoints can be loaded with causal_graph.models.predict(path, raw_features, edges). Only load trusted .joblib files.

Not built: GRU, fusion, SHAP and graph explanations, API, frontend, or Docker. Per-transaction GRU histories are not present in this dataset.

## Project handover

- [Architecture](ARCHITECTURE.md) describes implemented data flow and boundaries.
- [Methodology](METHODOLOGY.md) documents the temporal protocol and leakage caveats.
- [Experiments](EXPERIMENTS.md) distinguishes verified smoke checks from missing benchmarks.
- [Limitations](LIMITATIONS.md) lists unsupported claims and deferred capabilities.
- [Learning guide](LEARNING_GUIDE.md) explains the implemented graph and evaluation concepts.
- [Demo walkthrough](DEMO.md) gives a reproducible local run sequence.
