"""Train and evaluate: python -m causal_graph.train --data DIR"""
import argparse, json, platform
from importlib.metadata import version
from pathlib import Path
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from .data import N_LOCAL, load
from .metrics import evaluate
from .models import CONVS, GNN_CONFIG, save, train_gnn

def run(data, out="artifacts", seeds=3, epochs=200, models=None):
    d = load(data)
    if d["x"].shape[1] != 165:
        raise ValueError("expected 165 feature columns; local/aggregated schema would be wrong")
    available = {"logreg", "xgboost", "iforest", *CONVS}
    selected = tuple(available if models is None else models)
    unknown = set(selected) - available
    if unknown:
        raise ValueError(f"unknown model names: {sorted(unknown)}")
    if not selected:
        raise ValueError("select at least one model")
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    y, tr, split = d["y"], d["masks"]["train"], d["report"]["split"]
    past = d["t"] <= split["train_end"]
    names = [f"local_{i+1:03}" for i in range(N_LOCAL)] + [f"agg_{i+1:03}" for i in range(165 - N_LOCAL)]
    versions = {p: version(p) for p in ("numpy", "scikit-learn", "xgboost", "torch", "torch-geometric")}
    versions["python"] = platform.python_version()
    results = {}

    def finish(kind, fs, seed, model, scores, config, probability=True, extra=None):
        metrics, th, cal = evaluate(d, scores, probability)
        stem = f"{kind}_{fs}_{seed}"
        save(out / stem, model, {"kind": kind, "feature_set": fs, "seed": seed, "config": config,
            "n_features": len(schema), "n_input_columns": 165, "feature_names": schema, "split": split,
            "data_sha256": d["report"]["sha256"], "versions": versions, "threshold": th,
            "calibrator": cal, "edge_direction": "source_to_target"}, d["mean"], d["std"])
        np.savez_compressed(out / f"{stem}_scores.npz", score=scores)
        results[stem] = {**metrics, **(extra or {})}
        print(f"{stem:22} PR-AUC={metrics['pr_auc']:.3f} F1={metrics['f1']:.3f}", flush=True)

    for fs, width in (("all", 165), ("local", N_LOCAL)):
        x, schema = d["x"][:, :width], names[:width]
        if "logreg" in selected:
            # Deterministic for fixed data/configuration; repeated seeds add no information.
            seed = 0
            lr_cfg = {"max_iter": 3000, "class_weight": "balanced", "random_state": seed}
            lr = LogisticRegression(**lr_cfg).fit(x[tr], y[tr])
            finish("logreg", fs, seed, lr, lr.predict_proba(x)[:, 1], lr_cfg,
                   extra={"converged": bool(lr.n_iter_[0] < lr_cfg["max_iter"])})
        if "xgboost" in selected:
            for seed in range(seeds):
                xgb_cfg = {"n_estimators": 300, "max_depth": 6, "learning_rate": 0.05,
                           "subsample": 0.8, "colsample_bytree": 0.8,
                           "scale_pos_weight": float((y[tr] == 0).sum() / (y[tr] == 1).sum())}
                xgb = XGBClassifier(**xgb_cfg, random_state=seed).fit(x[tr], y[tr])
                finish("xgboost", fs, seed, xgb, xgb.predict_proba(x)[:, 1], xgb_cfg)
        if "iforest" in selected:
            for seed in range(seeds):
                iso = IsolationForest(random_state=seed).fit(x[past])
                finish("iforest", fs, seed, iso, -iso.score_samples(x), {}, probability=False)
        for kind in CONVS:
            if kind in selected:
                for seed in range(seeds):
                    net, scores, log = train_gnn(d, x, kind, seed, epochs, split["train_end"])
                    finish(kind, fs, seed, net, scores, {**GNN_CONFIG, "epochs": epochs}, extra={"training": log})

    summary = {}
    for group in sorted({k.rsplit("_", 1)[0] for k in results}):
        runs = [v for k, v in results.items() if k.rsplit("_", 1)[0] == group]
        summary[group] = {m: {"mean": float(np.mean([r[m] for r in runs])),
                              "std": float(np.std([r[m] for r in runs])), "runs": len(runs)}
                          for m in ("pr_auc", "roc_auc", "f1")}
    result = {"data": d["report"], "versions": versions, "summary": summary, "results": results}
    (out / "results.json").write_text(json.dumps(result, indent=2))
    return result

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--data", required=True); a.add_argument("--out", default="artifacts")
    a.add_argument("--seeds", type=int, default=3); a.add_argument("--epochs", type=int, default=200)
    a.add_argument("--models", nargs="+", choices=["logreg", "xgboost", "iforest", *CONVS], default=None)
    r = run(**vars(a.parse_args()))
    if not r["data"]["matches_published_counts"]:
        print("WARNING: input does not match published Elliptic counts; do not report these as benchmarks.")
