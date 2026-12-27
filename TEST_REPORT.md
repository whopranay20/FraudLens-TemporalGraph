# Test report

## Portfolio application verification

The final Python suite passed 13 tests and 27 subtests with 14 warnings in 37.62 seconds. The React TypeScript/Vite build passed. Real-data API tests exercised prediction, graph, SHAP and SQLite review persistence. Browser checks covered navigation, transaction inspection and model comparisons. See FINAL_PROJECT_REPORT.md for commands and remaining gaps.

## Current verification

- Command from the project directory: `python -m pytest -q -p no:cacheprovider`, using the project CPU environment with `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`.
- Result after the validation-boundary correction — **10 passed, 24 subtests passed, 0 failed, 0 skipped** in 31.10 seconds on the final run.
- The run emitted 13 upstream deprecation warnings. Coverage was not measured.
- Tests use synthetic fixtures. They establish pipeline behavior, not benchmark performance.

## Coverage of behavior

| Area | Checks |
|---|---|
| Data | Chronological split, unknown labels, malformed inputs, train-only scaling |
| Metrics | Hand-checked ECE and @K; threshold and calibration invariant to test-label changes |
| Graphs | Directed message flow, test-period perturbation invariance, validation-only epoch scoring |
| Checkpoints | Ten synthetic model checkpoints reload with matching scores and flags; wrong width rejected |
| Selection | CLI runs only selected model families |

The real-data checkpoint and metric verification procedure is recorded in `FINAL_VERIFICATION_REPORT.md`. API, UI, temporal and fusion tests do not exist because those components are not implemented.
