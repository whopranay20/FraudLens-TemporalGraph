"""Separate, explicitly labelled random and synthetic-shift diagnostics."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from causal_graph.data import load, scale
from causal_graph.metrics import evaluate
from causal_graph.models import predict


def main(data, checkpoint, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    d = load(data)
    known = np.flatnonzero(d["y"] >= 0)
    random_runs = {}
    for seed in range(3):
        train, rest = train_test_split(known, test_size=0.3, stratify=d["y"][known], random_state=seed)
        val, test = train_test_split(rest, test_size=0.5, stratify=d["y"][rest], random_state=seed)
        masks = {}
        for name, idx in (("train", train), ("val", val), ("test", test)):
            mask = np.zeros(len(d["y"]), dtype=bool)
            mask[idx] = True
            masks[name] = mask
        raw = d["raw"][:, :93].astype(np.float64)
        mean, std = raw[train].mean(0), raw[train].std(0)
        std[std < 1e-8] = 1
        x = scale(raw, mean, std)
        model = LogisticRegression(class_weight="balanced", max_iter=3000, random_state=seed).fit(x[train], d["y"][train])
        scores = model.predict_proba(x)[:, 1]
        metrics, threshold, calibrator = evaluate({**d, "masks": masks}, scores)
        joblib.dump({"model": model, "mean": mean, "std": std, "threshold": threshold,
                     "calibrator": calibrator}, out / f"random_lr_{seed}.joblib")
        np.savez_compressed(out / f"random_lr_{seed}.npz", scores=scores, **masks)
        random_runs[str(seed)] = metrics
    # Fixed perturbation on 20% of test nodes, including unknowns. No refitting.
    test = np.flatnonzero(d["t"] > d["report"]["split"]["val_end"])
    affected = np.zeros(len(d["y"]), dtype=bool)
    affected[np.random.default_rng(42).choice(test, size=len(test)//5, replace=False)] = True
    shifted = d["raw"].copy()
    shifted[affected, 0] += float(d["std"][0])
    original = predict(checkpoint, d["raw"])["score"]
    changed = predict(checkpoint, shifted)["score"]
    base_metrics, _, _ = evaluate(d, original)
    shift_metrics, _, _ = evaluate(d, changed)
    z = np.abs((shifted[:, 0] - d["mean"][0]) / d["std"][0])
    cutoff = float(np.quantile(z[d["masks"]["val"]], 0.95))
    labelled_test = d["masks"]["test"]
    detection = float(roc_auc_score(affected[labelled_test], z[labelled_test]))
    np.savez_compressed(out / "shift_scores.npz", score=changed, affected=affected, ood_score=z)
    result = {"dataset_sha256": d["report"]["sha256"], "random_split_diagnostic": random_runs,
              "random_split": "stratified labelled nodes 70/15/15; local features; seeds 0-2",
              "synthetic_shift": {"checkpoint": str(checkpoint), "seed": 42, "fraction": 0.2,
                  "feature": "local_001", "magnitude": "+1 training standard deviation",
                  "affected_test_nodes": int(affected.sum()), "ood_score": "absolute standardized local_001",
                  "ood_cutoff_validation_95pct": cutoff, "ood_auc_labelled_test": detection,
                  "baseline": base_metrics, "shifted": shift_metrics}}
    (out / "diagnostics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("Saved separate random-split and synthetic-shift diagnostics.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    main(**vars(parser.parse_args()))
