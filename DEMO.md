# Demo walkthrough

This walkthrough demonstrates the code path on a local dataset. It does not demonstrate real-data model quality unless the original licensed feature, class, and edge files are supplied.

1. Create the CPU environment using the README instructions.
2. Place the three original Elliptic CSV files in a local data directory.
3. Run `python -m pytest -q` to check synthetic fixtures and regression behavior.
4. Run `python scripts/verify_graph.py data` only when class and edge files are available; its step assignments are inferred from components.
5. Run `python -m causal_graph.train --data data --out artifacts --seeds 3 --epochs 200`.
6. Inspect `artifacts/results.json`; confirm `matches_published_counts` is true and retain the split, package versions, and input hashes with any report.
7. Load a trusted saved checkpoint with `causal_graph.models.predict`. GNN checkpoints require the graph edge index; feature inputs must follow the saved schema.

Describe results as a research comparison. Do not present flags as proof of wrongdoing, infer causality, or report synthetic outputs as Elliptic benchmark scores.
