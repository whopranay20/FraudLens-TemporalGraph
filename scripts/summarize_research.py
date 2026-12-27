"""Summarize saved chronological runs without retraining."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from causal_graph.data import load
from causal_graph.experiments import metadata
from causal_graph.metrics import platt, disagreement_cutoff, best_f1_threshold


def run(data, folders, output):
    d = load(data)
    test = d["masks"]["test"]
    y = d["y"][test]
    groups = {}
    for folder in map(Path, folders):
        report = json.loads((folder / "results.json").read_text(encoding="utf-8"))
        if report["data"]["sha256"] != d["report"]["sha256"]:
            raise ValueError("dataset mismatch")
        for stem, metrics in report["results"].items():
            path = folder / f"{stem}.pt"
            if not path.exists():
                path = folder / f"{stem}.joblib"
            meta = metadata(path)
            with np.load(folder / f"{stem}_scores.npz") as f:
                scores = f["score"]
            key = meta["kind"] + "_" + meta["feature_set"]
            prob = platt(scores, meta["calibrator"]) if meta["calibrator"] else None
            groups.setdefault(key, []).append((metrics, scores, prob))
    rng = np.random.default_rng(42)
    results = {}
    for key, runs in groups.items():
        metrics = [r[0] for r in runs]
        # Bootstrap the mean score over seeds on the same labelled test population.
        mean_score = np.mean([r[1][test] for r in runs], axis=0)
        boots = []
        for _ in range(200):
            idx = rng.integers(0, len(y), len(y))
            boots.append(average_precision_score(y[idx], mean_score[idx]))
        row = {m: {"mean": float(np.mean([r[m] for r in metrics])),
                   "std": float(np.std([r[m] for r in metrics]))}
               for m in ("pr_auc", "roc_auc", "precision", "recall", "f1")}
        row["ensemble_score_ap_bootstrap_95"] = np.quantile(boots, [0.025, 0.975]).tolist()
        if len(runs) > 1 and all(r[2] is not None for r in runs):
            probs = np.stack([r[2] for r in runs])
            val = d["masks"]["val"]
            cutoff = disagreement_cutoff(probs, val)
            threshold = best_f1_threshold(d["y"][val], probs[:, val].mean(0))
            uncertainty = probs[:, test].std(0)
            error = (probs[:, test].mean(0) >= threshold) != y
            flagged = uncertainty > cutoff
            row["disagreement_review"] = {
                "validation_95pct_cutoff": cutoff, "ensemble_probability_threshold": threshold,
                "test_flag_fraction": float(flagged.mean()),
                "error_rate_flagged": float(error[flagged].mean()) if flagged.any() else None}
            row["uncertainty_error_auc"] = (float(roc_auc_score(error, uncertainty))
                                            if len(np.unique(error)) == 2 else None)
        row["runs"] = len(runs)
        results[key] = row
    Path(output).write_text(json.dumps({"seed": 42, "bootstrap_repeats": 200,
        "note": "Intervals describe AP of mean raw scores, not mean per-seed AP.",
        "groups": results}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--folders", nargs="+", required=True)
    p.add_argument("--output", required=True)
    run(**vars(p.parse_args()))
