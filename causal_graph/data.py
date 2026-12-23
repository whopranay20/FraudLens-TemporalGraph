"""Elliptic loading, validation, chronological split and train-only scaling."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

FILES = ("elliptic_txs_features.csv", "elliptic_txs_classes.csv", "elliptic_txs_edgelist.csv")
LABELS = {"1": 1, "2": 0, "unknown": -1}  # 1 = illicit
PUBLISHED = {"nodes": 203769, "edges": 234355, "features": 165, "time_steps": 49,
             "labels": {"1": 4545, "2": 42019, "unknown": 157205}}
N_LOCAL = 93  # x[:, :93] are local features; the rest are one-hop aggregates (Weber et al. 2019)

def sha256(path):
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()

def scale(x, mean, std):
    return ((x - mean) / std).astype(np.float32)

def integers(series, what):
    if not pd.api.types.is_integer_dtype(series):
        raise ValueError(f"{what} must be integers with no missing values (got {series.dtype})")
    return series.to_numpy(np.int64)

def load(root, train_end=29, val_end=34):
    root = Path(root)
    f = pd.read_csv(root / FILES[0], header=None)
    c = pd.read_csv(root / FILES[1], dtype={"class": str})
    e = pd.read_csv(root / FILES[2])
    if list(c.columns) != ["txId", "class"] or list(e.columns) != ["txId1", "txId2"]:
        raise ValueError("unexpected CSV columns")
    ids, t = integers(f[0], "feature txId"), integers(f[1], "time step")
    cid = integers(c.txId, "class txId")
    if len(np.unique(ids)) != len(ids) or len(np.unique(cid)) != len(cid):
        raise ValueError("duplicate txId")
    if set(ids) != set(cid):
        raise ValueError("feature and class files list different txIds")
    if not all(pd.api.types.is_numeric_dtype(d) for d in f.dtypes):
        raise ValueError("non-numeric feature column")
    raw = f.iloc[:, 2:].to_numpy(np.float32)  # time step is not a feature
    if not np.isfinite(raw).all():
        raise ValueError("missing or non-finite features")
    labels = c.set_index("txId")["class"].reindex(ids)
    if not labels.isin(list(LABELS)).all():
        raise ValueError("missing or unrecognised class")
    y = labels.map(LABELS).to_numpy(np.int64)
    pos = pd.Series(np.arange(len(ids)), index=ids)
    src = pos.reindex(integers(e.txId1, "txId1")).to_numpy()
    dst = pos.reindex(integers(e.txId2, "txId2")).to_numpy()
    if np.isnan(src).any() or np.isnan(dst).any():
        raise ValueError("edge refers to a missing node")
    edges = np.stack([src, dst]).astype(np.int64)
    if (t[edges[0]] != t[edges[1]]).any():
        raise ValueError("cross-time edge")
    if (edges[0] == edges[1]).any() or e.duplicated().any():
        raise ValueError("self-loop or duplicate edge")
    if not train_end < val_end < t.max():
        raise ValueError("split boundaries must satisfy train_end < val_end < last step")
    known = y >= 0
    masks = {"train": known & (t <= train_end),
             "val": known & (t > train_end) & (t <= val_end),
             "test": known & (t > val_end)}
    for name, m in masks.items():
        if set(y[m]) != {0, 1}:
            raise ValueError(f"{name} split lacks a class")
    fit = raw[t <= train_end].astype(np.float64)
    mean, std = fit.mean(0), fit.std(0)
    std[std < 1e-8] = 1
    counts = {k: int((y == v).sum()) for k, v in LABELS.items()}
    report = {"nodes": len(ids), "edges": len(e), "features": raw.shape[1],
              "time_steps": len(np.unique(t)), "labels": counts,
              "split": {"train_end": train_end, "val_end": val_end},
              "split_labelled": {n: {"illicit": int(y[m].sum()), "licit": int((y[m] == 0).sum())} for n, m in masks.items()},
              "duplicate_feature_rows": int(f.iloc[:, 1:].duplicated().sum()),
              "sha256": {n: sha256(root / n) for n in FILES}}
    report["matches_published_counts"] = all(report[k] == v for k, v in PUBLISHED.items())
    return dict(x=scale(raw, mean, std), raw=raw, y=y, t=t, edges=edges, masks=masks,
                mean=mean, std=std, report=report)
