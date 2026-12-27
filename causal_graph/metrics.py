"""Evaluation. Threshold and calibrator are fitted on validation; test is only scored."""
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
    precision_recall_curve, precision_recall_fscore_support, roc_auc_score)

def ece(y, p, bins=10, equal_count=False):
    """Positive-class expected calibration error."""
    if equal_count:
        groups = np.array_split(np.argsort(p, kind="stable"), bins)
    else:
        b = np.minimum((p * bins).astype(int), bins - 1)
        groups = [np.flatnonzero(b == i) for i in range(bins)]
    return float(sum(abs(y[g].mean() - p[g].mean()) * len(g) for g in groups if len(g)) / len(y))

def logit(p):
    p = np.clip(np.asarray(p, np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))

def platt(p, cal):
    return expit(cal["a"] * logit(p) + cal["b"])

def disagreement_cutoff(probabilities, validation):
    """Set the disagreement review cutoff using validation predictions only."""
    return float(np.quantile(np.std(probabilities[:, validation], axis=0), 0.95))

def best_f1_threshold(y, scores):
    p, r, thresholds = precision_recall_curve(y, scores)
    return float(thresholds[np.argmax((2 * p * r / np.maximum(p + r, 1e-12))[:-1])])

def at_k(y, s, k):
    top = np.argsort(-s, kind="stable")[:k]
    return {"k": len(top), "precision_at_k": float(y[top].mean()),
            "recall_at_k": float(y[top].sum() / y.sum()) if y.sum() else None,
            "max_recall_at_k": float(min(len(top), y.sum()) / y.sum()) if y.sum() else None}

def prf(y, pred):
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    return {"precision": float(p), "recall": float(r), "f1": float(f)}

def evaluate(d, s, probability=True, k=100):
    """Ranking population for @K: labelled test nodes only, pooled and per time step."""
    y, t, va, te = d["y"], d["t"], d["masks"]["val"], d["masks"]["test"]
    th = best_f1_threshold(y[va], s[va])
    yt, st = y[te], s[te]
    out = {**prf(yt, st >= th), "threshold": th,
           "pr_auc": float(average_precision_score(yt, st)), "roc_auc": float(roc_auc_score(yt, st)),
           "test_prevalence": float(yt.mean()), "population": int(te.sum()), "pooled_at_k": at_k(yt, st, k),
           "confusion_tn_fp_fn_tp": confusion_matrix(yt, st >= th, labels=[0, 1]).ravel().tolist()}
    cal = None
    if probability:
        m = LogisticRegression(C=1e6, max_iter=1000).fit(logit(s[va])[:, None], y[va])
        cal = {"a": float(m.coef_[0, 0]), "b": float(m.intercept_[0])}
        out["calibration"] = {name: {"brier": float(brier_score_loss(yt, q)), "ece_width": ece(yt, q),
                                     "ece_count": ece(yt, q, equal_count=True)}
                              for name, q in (("raw", st), ("platt", platt(st, cal)))}
        base = np.full(len(yt), y[va].mean())
        out["calibration"]["constant_val_prevalence"] = {"brier": float(brier_score_loss(yt, base))}
    out["by_step"] = {}
    for step in np.unique(t[te]):
        i = te & (t == step)
        out["by_step"][int(step)] = {**prf(y[i], s[i] >= th), **at_k(y[i], s[i], k), "illicit": int(y[i].sum())}
    return out, th, cal
