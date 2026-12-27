# Methodology

## Data and split

The three Elliptic CSVs in ignored `data/` were loaded by `causal_graph.data.load`. The run records file SHA-256 values, 203,769 transactions, 234,355 directed edges, 165 numeric features, and 49 time steps. Labels map illicit to 1, licit to 0, and unknown to -1. Unknown-labelled nodes stay in the graph, but the supervised loss and labelled metrics exclude them.

The executed chronological split is train steps 1–29, validation 30–34, and test 35–49. Each period contains both known classes. Scaler means and standard deviations use rows from steps 1–29 only. The split is chosen from the observed label counts and is not directly comparable to results that train through step 34.

## Prediction-time assumption

The benchmark scores a transaction after its entire time-step graph is available. It does not model an online prediction at transaction arrival. The loader checks that every edge joins nodes from the same recorded step. GraphSAGE sends messages from source to target, with two layers, so each node aggregates from predecessors up to two hops away.

The data format does not reveal whether the final 72 anonymous aggregate columns use information from later transactions. The first 93 columns are treated as local features based on the dataset literature, not independently established by the CSV. Therefore the local-only comparison is the conservative feature baseline; the all-feature benchmark is conditional on feature availability.

## Models and fitting

- Logistic Regression uses balanced class weights, `max_iter=3000`, and a fixed seed. It is deterministic, so it is run once per feature set.
- XGBoost uses 300 estimators, depth 6, learning rate 0.05, row and feature sampling of 0.8, and training-label-derived `scale_pos_weight`. Seeds 0, 1, and 2 vary the sampled trees.
- GraphSAGE uses two SAGEConv layers, hidden width 64, dropout 0.3, Adam at 0.01, weight decay 0.0005, and weighted binary cross-entropy. Training gradients use the induced graph through step 29. Each epoch scores only the induced validation graph. The best epoch is selected by validation PR-AUC for up to 200 epochs. The full graph is scored after checkpoint selection. Seeds are 0, 1, and 2.
- GAT uses the same training protocol and two GATConv layers. GATConv adds self-loops by default. Both graph models use all available incoming neighbours in each period rather than sampled neighbourhoods. This full-batch prototype has higher memory requirements than a sampled implementation.

The earlier GraphSAGE run scored the full disconnected graph during each epoch, although only validation labels selected the checkpoint. It is retained as historical evidence. The corrected run separates validation scoring from final full-graph inference and is stored under `artifacts/final_verification/`.

Each family is fit separately using either all 165 columns or the first 93 local columns. Validation labels select the F1-maximizing threshold and fit a Platt calibration map for supervised models. Isolation Forest returns an anomaly score without a probability. Test labels are used only for final metrics.

## Reporting

PR-AUC is the primary ranking metric. The run also records ROC-AUC, precision, recall, F1, threshold, confusion matrix, pooled and per-step precision/recall at K=100, Brier score, and 10-bin equal-width and equal-count ECE for supervised probabilities before and after Platt scaling. @K ranks labelled test nodes only, not the full set of transactions that a deployed queue would contain. Results link to input hashes, split, seed, configuration, software versions, threshold, and saved checkpoint in `artifacts/final_tabular/`, `artifacts/final_verification/` and checkpoint metadata.

This is one chronological benchmark, not a random-split diagnostic or controlled-shift experiment. All test IDs are unseen in the training graph, so the unseen-node comparison uses the same test population. The models produce predictive review signals and do not establish causality or prove wrongdoing.
