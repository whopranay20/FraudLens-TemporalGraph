# Methodology

## Data provenance and split

The intended split is train steps 1–29, validation 30–34, test 35–49. Graph-only counts inferred from component order are 2,871 / 23,510 labelled illicit / licit for steps 1–29, 591 / 2,922 for 30–34, and 1,083 / 15,587 for 35–49. These are not verified original time-step assignments: the feature CSV, which contains the time-step column used by the loader, is not included. Weber et al. (2019) train on steps 1–34, so results here are not directly comparable. Models are not refitted on 1–34.

## Prediction time (an assumption)

Scoring is a batch job run **after a time step's graph is complete**. It is not scoring at the moment a transaction is created.

## Transductive limits

- Within a test step, all nodes and edges of that step, including unlabelled ones, are present at inference.
- Across steps the GNNs are applied inductively: there are no cross-step edges (enforced by the loader), and gradients see only steps 1–29.
- The scaler and Isolation Forest use features of all steps 1–29 nodes, including unknown-label ones. No labels are involved.
- Labels are assumed available immediately. Real investigations lag, so this is optimistic.
- One validation period selects the GNN epoch, the threshold and the calibrator. Test is only scored.

## Graph

txId1 -> txId2 is a flow of bitcoin. Messages go source to target, so a node hears only from predecessors, up to two hops.
The 93 local columns plus forward-only messages use no successor transactions.
The 72 aggregated columns include **successor** (forward one-hop) statistics (Weber et al.), so "all" may use information from after a transaction's creation.
Compare "local" and "all" separately. Column meanings are anonymised; the 93/72 boundary rests on the paper.

## Models

- Logistic regression (balanced weights), XGBoost (positive weight), Isolation Forest (anomaly score, not a probability).
- GraphSAGE (mean aggregation) and GAT (one head, default self-loops): two layers, 64 hidden, dropout 0.3, full batch, no sampling.

## Metrics

- Threshold maximises validation F1.
- Precision@100 and Recall@100 rank **labelled test nodes only**, pooled and per time step; unknown nodes never enter. The maximum attainable recall is reported, since K=100 caps pooled recall near 0.09.
- Excluding unknowns means @K does not describe a live queue containing every transaction.
- Calibration: Platt scaling fitted on validation; test Brier and ECE (10 equal-width and 10 equal-count bins), raw and calibrated, against a constant validation-prevalence baseline. Drift may defeat calibration.

All model tests use synthetic data unless original feature files are supplied. The graph-only checks and timing do not constitute model evaluation.
