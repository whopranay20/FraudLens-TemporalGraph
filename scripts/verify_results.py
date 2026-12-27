"""Reload trusted local checkpoints and independently recalculate saved metrics."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from causal_graph.data import FILES, load
from causal_graph.metrics import evaluate
from causal_graph.models import predict
from causal_graph.temporal import MODES, predict_temporal


def verify_attention(checkpoint, data, prediction):
    """Check first-layer GAT coefficients on one real held-out time step."""
    import torch
    from causal_graph.models import GNN, induced_graph, score_gnn

    saved = torch.load(checkpoint, weights_only=True)
    meta = saved["meta"]
    net = GNN("gat", meta["n_features"], **meta["config"])
    net.load_state_dict(saved["state_dict"])
    net.eval()
    step = int(data["t"][data["masks"]["test"]].min())
    keep = data["t"] == step
    x, edges = induced_graph(data["x"][:, :meta["n_features"]], data["edges"], keep)
    with torch.no_grad():
        _, (links, alpha) = net.a(torch.from_numpy(x), torch.from_numpy(edges), return_attention_weights=True)
        sums = torch.zeros((len(x), alpha.shape[1]))
        sums.index_add_(0, links[1], alpha)
        torch.testing.assert_close(sums, torch.ones_like(sums), rtol=1e-5, atol=1e-6)
        if not torch.isfinite(alpha).all() or (alpha < 0).any():
            raise AssertionError("invalid attention coefficients")
    np.testing.assert_allclose(score_gnn(net, x, edges), prediction["score"][keep], rtol=1e-5, atol=1e-6)
    print(f"PASS GAT attention normalization and isolated-step inference, step {step}", flush=True)


def verify_unseen(ids, data):
    """Check ID overlap for all graph nodes, including unknown labels."""
    split = data["report"]["split"]
    train = ids[data["t"] <= split["train_end"], 0]
    test = ids[data["t"] > split["val_end"], 0]
    overlap = np.intersect1d(train, test)
    if len(overlap):
        raise AssertionError("test IDs overlap training graph")
    print(json.dumps({"unseen_test_nodes": len(test), "training_graph_nodes": len(train),
                      "overlap": len(overlap), "labelled_test_nodes": int(data["masks"]["test"].sum())}),
          flush=True)


def compare(actual, expected, path="metrics"):
    """Compare JSON-compatible metric trees with a small numeric tolerance."""
    if isinstance(actual, dict):
        if not isinstance(expected, dict) or actual.keys() != expected.keys():
            raise AssertionError(f"{path}: keys differ")
        for key in actual:
            compare(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(actual, list):
        if not isinstance(expected, list) or len(actual) != len(expected):
            raise AssertionError(f"{path}: list lengths differ")
        for i, (a, b) in enumerate(zip(actual, expected)):
            compare(a, b, f"{path}[{i}]")
    elif isinstance(actual, (float, int)) and not isinstance(actual, bool):
        if not isinstance(expected, (float, int)) or not math.isclose(actual, expected, rel_tol=1e-5, abs_tol=1e-6):
            raise AssertionError(f"{path}: {actual} != {expected}")
    elif actual != expected:
        raise AssertionError(f"{path}: values differ")


def verify(data, folder, models=None, example_ids=None, attention=False):
    folder = Path(folder)
    result = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    if result["data"]["sha256"] != data["report"]["sha256"]:
        raise AssertionError("dataset hashes differ")
    count = 0
    for stem, stored in result["results"].items():
        kind = stem.split("_")[0]
        if models and kind not in models:
            continue
        checkpoint = folder / f"{stem}.pt"
        if not checkpoint.exists():
            checkpoint = folder / f"{stem}.joblib"
        if kind in MODES or stem.startswith("graph_only_"):
            prediction = predict_temporal(checkpoint, data["raw"], data["edges"], data["t"],
                                          data["raw"], data["t"])
            kind = stem.rsplit("_", 2)[0]
        else:
            prediction = predict(checkpoint, data["raw"], data["edges"])
        meta = prediction["meta"]
        if (meta["kind"] != kind or meta["data_sha256"] != data["report"]["sha256"]
                or meta["split"] != data["report"]["split"]
                or f'{meta["kind"]}_{meta["feature_set"]}_{meta["seed"]}' != stem):
            raise AssertionError(f"{stem}: metadata mismatch")
        with np.load(folder / f"{stem}_scores.npz") as saved:
            np.testing.assert_allclose(prediction["score"], saved["score"], rtol=1e-5, atol=1e-6)
            metrics, threshold, calibrator = evaluate(data, saved["score"], kind != "iforest")
        # JSON converts step keys to strings.
        metrics = json.loads(json.dumps(metrics))
        compare(metrics, {key: stored[key] for key in metrics})
        compare(threshold, meta["threshold"], "threshold")
        compare(calibrator, meta["calibrator"], "calibrator")
        if attention and kind == "gat" and meta["feature_set"] == "all" and meta["seed"] == 0:
            verify_attention(checkpoint, data, prediction)
        if example_ids is not None and count == 0:
            i = int(np.flatnonzero(data["masks"]["test"])[0])
            print(json.dumps({"example_model": stem, "tx_id": int(example_ids[i, 0]),
                              "step": int(example_ids[i, 1]), "score": float(prediction["score"][i]),
                              "probability": (float(prediction["probability"][i])
                                              if prediction["probability"] is not None else None),
                              "review_flag": bool(prediction["flagged"][i])}), flush=True)
        count += 1
        print(f"PASS {stem}", flush=True)
    if not count:
        raise AssertionError("no matching results")
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--run", required=True, nargs="+")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--example", action="store_true")
    parser.add_argument("--attention", action="store_true")
    parser.add_argument("--unseen", action="store_true")
    args = parser.parse_args()
    data = load(args.data)
    ids = None
    if args.example or args.unseen:
        ids = pd.read_csv(Path(args.data) / FILES[0], header=None, usecols=[0, 1]).to_numpy()
        np.testing.assert_array_equal(ids[:, 1], data["t"])
    if args.unseen:
        verify_unseen(ids, data)
    total = sum(verify(data, folder, args.models, ids, args.attention) for folder in args.run)
    print(f"Verified {total} checkpoints and complete metric trees.")
