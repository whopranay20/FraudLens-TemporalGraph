# Test report

## Current verification

- Command: `python -m pytest -q`
- Environment: Windows x64, Python 3.12.16, conda-forge CPU PyTorch 2.15.0.
- Result: **7 passed, 22 subtests passed, 0 failed** in 157.18 seconds.
- Warnings: 1 PyTorch `torch.jit.script` deprecation warning and 8 scikit-learn `LogisticRegression(C=...)` deprecation warnings. These are upstream API deprecations, not test failures.

The environment was created from the project environment file and pinned requirements. All test data is synthetic; this run does not provide real-data model metrics.

## Coverage

| Test | Checks |
|---|---|
| split | Chronological order; unknown labels excluded |
| bad inputs (8 cases) | NaN, duplicate or float ID, cross-step edge, self-loop, missing node, bad label, extra ID |
| scaler | Changing later steps leaves statistics unchanged |
| metrics | ECE and @K against hand-computed values |
| forward messages | A change affects only itself and two hops downstream for GraphSAGE and GAT |
| test isolation | Changing test features and labels leaves GNN weights and earlier scores identical |
| checkpoints | Ten checkpoints across all five model types reload with the same scores and flags; wrong schema rejected |

The checkpoint test runs the model CLI on synthetic fixtures with one seed and three epochs. Its outputs are smoke-test artifacts, not benchmark results.
