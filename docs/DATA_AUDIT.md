# Elliptic data audit

## Provenance

The three CSVs were supplied in `Downloads/archive.zip` under `elliptic_bitcoin_dataset/` and staged in this project's ignored `data/` directory for audit. The archive does not establish an exact Kaggle download date or release identifier; those provenance fields remain unverified. File modification time inside the ZIP is not treated as the download date.

## Schema and integrity

| Check | Observed result |
|---|---:|
| Transactions / feature rows | 203,769 |
| Feature columns after transaction ID and time step | 165 |
| Unique time steps | 49 (1–49) |
| Directed edges | 234,355 |
| Illicit / licit / unknown labels | 4,545 / 42,019 / 157,205 |
| Duplicate transaction IDs | 0 |
| Duplicate edges | 0 |
| Self-loops / reciprocal pairs | 0 / 0 |
| Missing edge endpoints | 0 |
| Non-finite feature values | 0 (loader accepted all rows) |
| Cross-time-step edges | 0 (loader accepted all edges) |
| Published count comparison | Match |

Each transaction has one row and one scalar time-step value in the feature file. Feature/class ID sets matched. The 93-local / 72-aggregate division is a documented semantic assumption from the paper; anonymous columns alone do not verify the meaning or timing of those features.

## SHA-256

| File | SHA-256 |
|---|---|
| elliptic_txs_features.csv | `fd7f83573443c9e302e371d3f110e3b6224160f5d1ed8a287757936127800ff0` |
| elliptic_txs_classes.csv | `93e2e7b2405c735ba752bf6ba06b947561deddd1f5a8fc91e46f6a4c0e439493` |
| elliptic_txs_edgelist.csv | `a35053ba68a98e4382cae2ba65b9d9e36b23b6439e02dff084971b1b72a5156e` |

## Proposed chronological periods

| Period | Steps | Labelled nodes | Illicit | Licit | Unknown |
|---|---:|---:|---:|---:|---:|
| Train | 1–29 | 26,381 | 2,871 | 23,510 | 94,423 |
| Validation | 30–34 | 3,513 | 591 | 2,922 | 11,948 |
| Test | 35–49 | 16,670 | 1,083 | 15,587 | 50,834 |

All three periods contain both labelled classes. Unknown rows remain in the node set but do not enter supervised loss or labelled evaluation. This split is proposed for Phase 1; no real-data model metrics have been produced.

## Verification performed

- `python scripts/verify_graph.py data` — completed successfully; graph counts, IDs, components, labels, and edge integrity were printed.
- `causal_graph.data.load("data")` — completed successfully; checked feature schema, finite values, ID alignment, split masks, and cross-time edges; `matches_published_counts` was true.
- Existing package test run: `python -m pytest -q` — 7 passed, 22 subtests passed. It used synthetic fixtures; it did not train a benchmark on the Elliptic files.

## Important limitation

The edge and time checks establish that no supplied edge crosses the recorded time step. They do not establish whether the aggregate features use successor transactions or would be available by the specified prediction time. That must be resolved before interpreting full-feature results as transaction-time predictions.
