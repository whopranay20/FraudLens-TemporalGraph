# FraudLens TemporalGraph (CAUSAL-GRAPH)

A predictive research prototype for reviewing Elliptic Bitcoin transactions. Flags are candidates for human review. The project does not establish causality or performance on bank-card fraud.

## What is implemented

The Python pipeline validates the dataset, trains tabular, graph and temporal models, and saves checkpoints and evaluation results. A FastAPI service serves real checkpoint predictions to a React/TypeScript dashboard. Review records persist in SQLite by default. PostgreSQL is supported by the database URL but has not been verified on this host.

## Setup

Create the CPU environment from environment.yml, then install requirements-app.txt. Install Node.js 24 for the dashboard. Supply the three licensed Elliptic CSV files under data/. Their provenance and checksums are documented in docs/DATA_AUDIT.md.

    conda env create -f environment.yml
    conda activate causal-graph
    python -m pip install -r requirements-app.txt
    npm --prefix frontend ci
    npm --prefix frontend run build

## Reproduce

Use fresh output directories to preserve existing runs. The portfolio configuration reuses the baseline directories below.

    python -m causal_graph.train --data data --out artifacts/final_tabular --seeds 3 --epochs 200 --models logreg xgboost
    python -m causal_graph.train --data data --out artifacts/final_verification --seeds 3 --epochs 200 --models graphsage gat iforest
    python -m causal_graph.experiments --config configs/portfolio.json
    python -m scripts.verify_results --data data --run artifacts/final_tabular artifacts/final_verification artifacts/portfolio/advanced --example --attention --unseen
    python -m pytest -q -p no:cacheprovider

Data and artifacts are excluded from Git. Restore the separate model bundle from the private v1.0.0 release using MODEL_BUNDLE.md, and supply the dataset CSVs separately. The temporal runs use local features, three seeds and 20 epochs. Full-feature aggregate timing remains unverified.

## Demonstrate

    python -m uvicorn causal_graph.api:app --host 127.0.0.1 --port 8000

Open http://127.0.0.1:8000. See DEMO_GUIDE.md for the walkthrough and configuration. Docker Compose is prepared for a local demonstration, with clean startup still unverified.

## Documentation

- FINAL_PROJECT_REPORT.md records project scope and earlier verification.
- REFINEMENT_REPORT.md records the latest verification and remaining limitations.
- ARCHITECTURE.md and METHODOLOGY.md describe the system and evaluation boundaries.
- EXPERIMENTS.md and LIMITATIONS.md describe results and limitations.
- LEARNING_GUIDE.md explains the core concepts.
- docs/PDF_HANDOVER.md maps the specification to evidence and open items.
- MODEL_BUNDLE.md explains checkpoint restoration and verification.
- reports/README.md indexes metrics, model metadata and diagnostic results.

## Published results

Aggregate experiment outputs and diagnostics are indexed in reports/README.md. Raw datasets and model checkpoints are supplied separately.
