# Architecture

## Implemented flow

```text
Elliptic CSV files
        |
        v
causal_graph.data.load
  schema checks, chronological masks, train-only scaling
        |
        v
causal_graph.train.run
  logistic regression | XGBoost | Isolation Forest
  GraphSAGE | GAT
        |
        v
validation-selected threshold and calibration
        |
        v
artifacts/ (metrics, scores, self-describing checkpoints)
        |
        v
causal_graph.models.predict
```

`scripts/verify_graph.py` checks graph and label files without features. Its component-order time steps are inferred, so its output does not replace the feature file's actual time-step column.

## Boundaries

The current project is a research pipeline and checkpoint inference library. It has no HTTP service, dashboard, database, or deployment configuration. Model flags are candidates for human review, not findings of wrongdoing. No trained checkpoint or original feature CSV is included in this repository.

## Data and leakage controls

Unknown labels are omitted from supervised loss and labelled evaluation. Scaling fits only the training period. GNN gradients use the induced training-period subgraph. The loader rejects cross-time edges. The 72 aggregate features may include successor information; see METHODOLOGY.md before interpreting scores as transaction-time predictions.
