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

## Graph representation

An adjacency representation records which source and target nodes share an edge. The code stores two rows of node indices in data.load. In-degree counts incoming edges and out-degree counts outgoing edges. The graph endpoint returns a bounded set of immediate neighbours. GraphSAGE combines a node's own features with aggregated incoming neighbour features in models.GNN. Its learned hidden vectors are embeddings. Sampling a subset of neighbours can reduce memory, although this implementation uses the full induced graph.

GAT learns attention coefficients for incoming messages in GATConv. These weights describe the model's aggregation and do not prove that an edge caused an outcome.

## Time and fusion

In temporal.step_sequences, each step is summarized by its mean feature vector. The last eight steps form a sequence, with zeros on the left when history is short. A GRU updates a hidden vector using update and reset gates. The update gate controls how much previous state is retained. The reset gate controls how previous state contributes to a candidate state. PyTorch implements these gates in FusionNet.gru.

The fusion head concatenates graph embeddings, temporal embeddings and the transaction features. The graph-only and temporal-only modes disable branches so the comparison measures how performance changes when components are removed. The temporal-only mode includes transaction features. Test_temporal checks that later features cannot change earlier scores or fitted weights.

## Shift and uncertainty

Covariate shift changes the distribution of inputs. Concept drift changes the relationship between inputs and labels. The separate diagnostic perturbs one feature and measures changes without refitting. It cannot establish robustness to every real shift.

The API reports the standard deviation of calibrated probabilities across seeds as a disagreement proxy. A small spread can occur even when all models are wrong. The summary script measures how well disagreement ranks errors. Calibration and ranking quality are different questions. The API flags disagreement above the validation 95th percentile for additional review. This is a heuristic and may fail under shift.

## Model evidence

For Logistic Regression and XGBoost, the API uses SHAP to describe contributions in the model's feature space. For graph models, explanations.py differentiates the target logit with respect to standardized node inputs and multiplies each gradient by its input. It ranks nodes and features by sensitivity. Fusion explanations hold temporal context fixed, so they do not attribute the history branch. These values describe local model sensitivity and do not establish causation.

## Concepts in the code

A directed graph has nodes and ordered edges. In data.load, edges[0] holds source indices and edges[1] holds target indices. Incoming neighbours send messages to the target. In-degree counts incoming edges, and out-degree counts outgoing edges. Sampling a limited number of neighbours reduces memory and changes the approximation. This prototype processes full induced graphs.

GraphSAGE in models.GNN combines a node's features with aggregated incoming neighbour information. Its learned transformation can process new nodes when their features and neighbourhood are available. Two layers extend the receptive field to two hops. Full-batch execution limits scalability.

GAT uses learned attention coefficients to weight incoming messages. The coefficients depend on the current model and neighbourhood. They do not prove a causal relationship. scripts/verify_results.py checks attention normalization and isolated-step inference.

An embedding is a learned vector that summarizes inputs for a later layer. In temporal.FusionNet, the graph and GRU branches produce vectors. The classification head combines enabled vectors with transaction features. The GRU update and reset gates control how the hidden state uses prior context.

Class weighting increases the loss contribution of rare positive examples. Thresholds change the precision-recall trade-off, so metrics report both ranking and threshold-dependent outcomes. The validation period selects thresholds; the test period measures the resulting decisions.

An ablation removes a component while keeping the evaluation protocol fixed. MODES in temporal.py controls the graph, temporal and tabular branches. The temporal-only experiment also includes node features. Compare the saved graph-only, temporal-only and fusion runs under the same local-feature split. Improvements are empirical and can vary by seed.
