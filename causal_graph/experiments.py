"""Run configured experiments and export one transaction-level prediction table."""
import argparse
import csv
import gzip
import json
import platform
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from .data import FILES, N_LOCAL, load
from .metrics import evaluate, platt
from . import train
from .temporal import MODES, train_temporal


def run(config):
    data, out = config["data"], Path(config["out"])
    out.mkdir(parents=True, exist_ok=True)
    seeds, epochs = int(config["seeds"]), int(config["epochs"])
    if seeds < 1 or epochs < 1:
        raise ValueError("positive seeds and epochs required")
    features = config["features"]
    if not features or set(features) - {"all", "local"}:
        raise ValueError("features must be all or local")
    modes = config["temporal_models"]
    if set(modes) - set(MODES):
        raise ValueError("unknown temporal model")
    sources = [Path(p) for p in config.get("existing_runs", [])]
    if config.get("baseline_models"):
        base = out / "base"
        train.run(data, base, seeds, epochs, config["baseline_models"])
        sources.append(base)
    d = load(data)
    advanced = out / "advanced"
    advanced.mkdir(exist_ok=True)
    results = {}
    versions = {p: version(p) for p in ("numpy", "scikit-learn", "torch", "torch-geometric")}
    versions["python"] = platform.python_version()
    cfg = {"hidden": int(config.get("hidden", 32)), "length": int(config.get("length", 8)),
           "dropout": float(config.get("dropout", 0.2))}
    for fs in features:
        width = N_LOCAL if fs == "local" else d["x"].shape[1]
        names = [f"local_{i+1:03}" for i in range(N_LOCAL)] + [f"agg_{i+1:03}" for i in range(72)]
        for mode in modes:
            for seed in range(seeds):
                net, scores, history = train_temporal(d, d["x"][:, :width], mode, seed, epochs, **cfg)
                metrics, threshold, cal = evaluate(d, scores)
                stem = f"{mode}_{fs}_{seed}"
                meta = {"kind": mode, "feature_set": fs, "seed": seed, "config": cfg,
                        "epochs": epochs, "n_features": width, "n_input_columns": 165,
                        "feature_names": names[:width], "split": d["report"]["split"],
                        "data_sha256": d["report"]["sha256"], "versions": versions,
                        "threshold": threshold, "calibrator": cal,
                        "scaler_mean": d["mean"][:width].tolist(), "scaler_std": d["std"][:width].tolist()}
                torch.save({"meta": meta, "state_dict": net.state_dict()}, advanced / f"{stem}.pt")
                np.savez_compressed(advanced / f"{stem}_scores.npz", score=scores)
                results[stem] = {**metrics, "training": history}
                print(f"{stem} PR-AUC={metrics['pr_auc']:.4f}", flush=True)
    if results:
        (advanced / "results.json").write_text(json.dumps(
            {"data": d["report"], "versions": versions, "results": results}, indent=2), encoding="utf-8")
        sources.append(advanced)
    export_predictions(data, d, sources, out)
    (out / "manifest.json").write_text(json.dumps(
        {"config": config, "runs": [str(p) for p in sources], "data": d["report"]}, indent=2), encoding="utf-8")


def metadata(path):
    return (torch.load(path, weights_only=True) if path.suffix == ".pt" else joblib.load(path))["meta"]


def export_predictions(data, d, sources, out):
    """Stream a canonical table; uncertainty is seed disagreement in probability space."""
    ids = pd.read_csv(Path(data) / FILES[0], header=None, usecols=[0]).iloc[:, 0].to_numpy()
    records, groups = [], {}
    for folder in sources:
        report = json.loads((folder / "results.json").read_text(encoding="utf-8"))
        if report["data"]["sha256"] != d["report"]["sha256"]:
            raise ValueError("dataset hash mismatch in source run")
        for stem in report["results"]:
            path = folder / f"{stem}.pt"
            if not path.exists():
                path = folder / f"{stem}.joblib"
            meta = metadata(path)
            with np.load(folder / f"{stem}_scores.npz") as saved:
                scores = saved["score"]
            prob = platt(scores, meta["calibrator"]) if meta["calibrator"] else None
            key = (meta["kind"], meta["feature_set"])
            if prob is not None:
                groups.setdefault(key, []).append(prob)
            records.append((meta, scores, prob, str(path)))
    spread = {k: np.std(v, axis=0) for k, v in groups.items() if len(v) > 1}
    split = d["report"]["split"]
    with gzip.open(out / "predictions.csv.gz", "wt", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["transaction_id", "step", "split", "seed", "model", "feature_set",
                         "raw_score", "score_kind", "fraud_probability", "anomaly_score",
                         "uncertainty_std", "checkpoint"])
        for meta, scores, prob, checkpoint in records:
            key = (meta["kind"], meta["feature_set"])
            for i in range(len(ids)):
                step = int(d["t"][i])
                period = "train" if step <= split["train_end"] else "val" if step <= split["val_end"] else "test"
                writer.writerow([int(ids[i]), step, period, meta["seed"], *key,
                                 float(scores[i]), "probability" if prob is not None else "anomaly",
                                 float(prob[i]) if prob is not None else "",
                                 float(scores[i]) if prob is None else "",
                                 float(spread[key][i]) if key in spread else "", checkpoint])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    args = p.parse_args()
    run(json.loads(Path(args.config).read_text(encoding="utf-8")))
