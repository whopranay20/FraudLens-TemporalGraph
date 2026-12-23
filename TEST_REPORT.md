# Test report

## Current verification

- Command: `..\causal-graph-env\python.exe -m pytest -q`
- Environment: Windows x64, Python 3.12.16, conda-forge CPU PyTorch 2.15.0.
- Result: **8 passed, 22 subtests passed, 0 failed** in 25.21 seconds.
- Warnings: 1 PyTorch `torch.jit.script` deprecation warning and 10 scikit-learn `LogisticRegression(C=...)` deprecation warnings. These are upstream API deprecations, not test failures.

The tests use synthetic fixtures. Separately, the real-data P0 benchmark completed successfully using the pinned project environment; see `EXPERIMENTS.md` and ignored `artifacts/phase1_verified/results.json`.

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
| model selection | CLI can restrict training to explicitly selected model families |

The checkpoint test runs the model CLI on synthetic fixtures with one seed and three epochs. Its outputs are smoke-test artifacts, not benchmark results. The real-data run separately saved 14 checkpoints and 14 score arrays: two deterministic Logistic Regression runs, six XGBoost runs, and six GraphSAGE runs. Its full metadata and metrics are stored in the ignored artifact directory.
