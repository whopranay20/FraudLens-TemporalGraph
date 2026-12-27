# CAUSAL-GRAPH demo

The dashboard presents predictive review signals for the Elliptic Bitcoin benchmark. It does not establish causality or prove wrongdoing.

## Prerequisites

Use the CPU environment from README.md, install requirements-app.txt and Node.js 24, and supply the licensed CSVs in data/. The demo also needs the saved runs under artifacts/final_tabular, artifacts/final_verification and artifacts/portfolio/advanced. These local files are excluded from Git.

## Start locally

From the repository root, with the project Python environment active

    python -m pip install -r requirements-app.txt
    npm --prefix frontend ci
    npm --prefix frontend run build
    python -m uvicorn causal_graph.api:app --host 127.0.0.1 --port 8000

Open http://127.0.0.1:8000 after the server starts. Initial model loading can take a while. The default review store is investigations.db.

If the runs are missing, follow the two baseline commands in EXPERIMENTS.md and then run

    python -m causal_graph.experiments --config configs/portfolio.json

## Three-minute walkthrough

1. Overview shows the benchmark and number of saved runs.
2. In Transaction Explorer, inspect transaction 54751137 with logreg_all_0. Compare the probability and review flag.
3. View evidence to see model-linked Logistic Regression SHAP values and observed neighbours. XGBoost also supports SHAP. Select fusion_local_0 and inspect again to see local graph sensitivity with temporal context held fixed.
4. Open Graph Intelligence and inspect the directed neighbourhood. Select a node to inspect its transaction ID.
5. Open Model Laboratory to compare saved PR-AUC, ROC-AUC and F1. The fusion and GRU runs use local features.
6. Open Investigation, inspect the transaction and save a review decision. Recent reviews are persisted locally.

## Troubleshooting

- Empty models or a failed first request usually means the data or run paths are missing. Check the server output and the paths in CG_RUNS.
- Set CG_DATA to the dataset directory and CG_RUNS to a comma-separated list of run directories if using different locations.
- Set CG_DATABASE to a SQLAlchemy database URL to use a different database. SQLite is the tested local default. PostgreSQL has not been verified here.
- Rebuild the frontend after editing it. The API serves frontend/dist when present.

The Compose configuration is available for a local demonstration with docker compose up --build. A clean container startup has not been verified on this host.
