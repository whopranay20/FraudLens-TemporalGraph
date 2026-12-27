"""Model-linked local sensitivity for graph predictions."""
import numpy as np
import torch

from .data import scale
from .models import GNN
from .temporal import FusionNet, step_sequences


def graph_sensitivity(path, raw, edges, steps, history_raw, history_steps, ids, target):
    """Logit gradient × standardized input, holding temporal context fixed."""
    checkpoint = torch.load(path, weights_only=True)
    meta = checkpoint["meta"]
    n = meta["n_features"]
    mean, std = np.array(meta["scaler_mean"]), np.array(meta["scaler_std"])
    x = torch.from_numpy(scale(raw[:, :n], mean, std)).requires_grad_(True)
    e = torch.from_numpy(edges)
    if meta["kind"] in ("graphsage", "gat"):
        net = GNN(meta["kind"], n, **meta["config"])
        net.load_state_dict(checkpoint["state_dict"])
        net.eval()
        logits = net(x, e)
    else:
        net = FusionNet(n, meta["kind"], **meta["config"])
        net.load_state_dict(checkpoint["state_dict"])
        net.eval()
        step = int(steps.max())
        length = meta["config"]["length"]
        # Only the current window is needed for the selected step.
        history = (history_steps <= step) & (history_steps > step - length)
        hist = scale(history_raw[history, :n], mean, std)
        seq = step_sequences(hist, history_steps[history], step, length)
        logits = net(x, e, torch.from_numpy(steps.copy()), torch.from_numpy(seq))
    gradient, = torch.autograd.grad(logits[target], x)
    values = (gradient * x).detach().numpy()
    strength = np.abs(values).sum(axis=1)
    candidates = np.argsort(-strength, kind="stable")[:10]
    nodes = []
    for i in candidates:
        if strength[i] == 0:
            continue
        features = np.argsort(-np.abs(values[i]), kind="stable")[:3]
        nodes.append({"transaction_id": int(ids[i]), "is_target": bool(i == target),
                      "features": [{"name": meta["feature_names"][j], "sensitivity": float(values[i, j])}
                                   for j in features]})
    return {"method": "logit gradient × standardized input", "nodes": nodes,
            "scope": "Local sensitivity with temporal context held fixed; not causal attribution."}
