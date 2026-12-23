# Technical learning guide

## Temporal evaluation

Split by time, not randomly. Fit preprocessing and select thresholds on earlier periods, then score a later period once. Random splits can put near-contemporaneous transactions on both sides and overstate generalization.

## Graph message passing

An edge `txId1 -> txId2` represents flow from source to target. The implemented GNNs pass messages in that direction; a node aggregates from predecessors. Two layers allow information to travel up to two edges. The test suite perturbs node features to check which scores can change.

## Imbalanced labels and unknowns

Illicit labels are rare. Logistic regression uses balanced class weights and XGBoost uses a positive-class weight. Unknown labels are not negatives: supervised training and labelled metrics exclude them. Isolation Forest emits an anomaly score rather than an illicit probability.

## Ranking, thresholds, and calibration

PR-AUC summarizes ranking quality under class imbalance. F1 depends on a threshold, selected on validation here. Calibration asks whether probability values match observed frequencies; Platt scaling is fitted on validation and evaluated on test. Calibration can drift over time.

## Feature timing caveat

The local/aggregate feature split is based on the cited paper, while feature meanings are anonymized. The aggregate columns may use successor statistics. A model using those columns may have information unavailable at transaction creation.
