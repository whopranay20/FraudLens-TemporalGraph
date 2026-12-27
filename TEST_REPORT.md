# Test report

## Latest verification

- python -m pytest -q -p no:cacheprovider — exit 0, 18 passed, 27 subtests passed, 14 warnings in 42.31 seconds.
- npm run build from frontend — exit 0, TypeScript and Vite succeeded.
- python -m scripts.verify_results --data data --run artifacts/final_tabular artifacts/final_verification artifacts/portfolio/advanced --example --attention --unseen — exit 0, 35 checkpoints and complete metric trees verified.
- python -m scripts.summarize_research --data data --folders artifacts/final_tabular artifacts/final_verification artifacts/portfolio/advanced --output artifacts/portfolio/summary_refined.json — exit 0.
- Local browser verification covered overview counts, prediction and dataset versions, graph navigation and model comparisons.
- The model manifest exported 35 records. The model bundle verification checked 73 entries. The chronological CSV and SVG were generated from saved run metrics.

The Python run emitted dependency deprecation and future warnings. No coverage percentage was measured. Synthetic tests check behavior, while checkpoint verification uses the locally supplied Elliptic data and saved runs.

## Boundaries

SQLite persistence was tested. PostgreSQL and a clean Docker Compose startup remain unverified. No production deployment or security assessment is claimed.
