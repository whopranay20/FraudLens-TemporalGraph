# Architecture

The project is a modular Python research application with a React dashboard.

- data.load validates IDs, directed edges, labels and time, and fits scaling on training steps.
- train.run fits tabular and graph baselines. temporal.FusionNet combines optional graph, GRU and transaction-feature branches.
- experiments.run coordinates configurations and exports predictions.csv.gz with transaction IDs, splits, seeds, scores and probability disagreement.
- metrics.evaluate selects thresholds and calibration on validation data. The test period supplies final metrics only.
- api.Service loads dataset and checkpoint metadata, predicts using the selected transaction's time-step graph, and returns bounded neighbour context. The API serves the built dashboard.
- api.Store persists review records in SQLite by default. A PostgreSQL URL can be configured, but that deployment has not been verified.
- Dockerfile and compose.yaml describe a local demonstration. Container startup has not been verified on the current host.
