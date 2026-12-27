"""Feature-only step histories and graph–temporal experiments."""
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch_geometric.nn import SAGEConv

from .data import scale
from .metrics import platt
from .models import induced_graph

MODES = {
    "graph_only": (True, False, False),
    "gru": (False, True, True),
    "fusion": (True, True, True),
}


def step_sequences(x, steps, last_step, length=8):
    """Left-pad missing history with zeros; each summary uses only its own step."""
    if length < 1 or last_step < 1 or np.any(steps < 1):
        raise ValueError("positive steps and sequence length required")
    means = np.zeros((last_step + 1, x.shape[1]), dtype=np.float32)
    for step in np.unique(steps[steps <= last_step]):
        means[step] = x[steps == step].mean(axis=0)
    seq = np.zeros((last_step + 1, length, x.shape[1]), dtype=np.float32)
    for step in range(1, last_step + 1):
        start = max(1, step - length + 1)
        seq[step, -(step - start + 1):] = means[start:step + 1]
    return seq


class FusionNet(torch.nn.Module):
    """Switchable graph, temporal and transaction-feature branches."""
    def __init__(self, width, mode, hidden=32, length=8, dropout=0.2):
        super().__init__()
        self.graph, self.temporal, self.tabular = MODES[mode]
        self.length, self.dropout = length, dropout
        if self.graph:
            self.g1, self.g2 = SAGEConv(width, hidden), SAGEConv(hidden, hidden)
        if self.temporal:
            self.gru = torch.nn.GRU(width, hidden, batch_first=True)
        size = hidden * (int(self.graph) + int(self.temporal)) + width * int(self.tabular)
        self.head = torch.nn.Sequential(torch.nn.Linear(size, hidden), torch.nn.ReLU(),
                                        torch.nn.Dropout(dropout), torch.nn.Linear(hidden, 1))

    def forward(self, x, edges, steps, sequences):
        parts = []
        if self.graph:
            h = torch.relu(self.g1(x, edges))
            parts.append(torch.relu(self.g2(h, edges)))
        if self.temporal:
            _, hidden = self.gru(sequences)
            parts.append(hidden[-1][steps])
        if self.tabular:
            parts.append(x)
        return self.head(torch.cat(parts, dim=1)).squeeze(-1)


def score(net, x, edges, steps, sequences):
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(torch.from_numpy(x), torch.from_numpy(edges),
                                 torch.from_numpy(steps.copy()), torch.from_numpy(sequences))).numpy()


def train_temporal(d, x, mode, seed, epochs, hidden=32, length=8, dropout=0.2, lr=0.01):
    if epochs < 1:
        raise ValueError("epochs must be positive")
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    split = d["report"]["split"]
    train_end, val_end = split["train_end"], split["val_end"]
    tr = d["t"] <= train_end
    va = (d["t"] > train_end) & (d["t"] <= val_end)
    xt, et = induced_graph(x, d["edges"], tr)
    xv, ev = induced_graph(x, d["edges"], va)
    seq = step_sequences(x, d["t"], val_end, length)
    net = FusionNet(x.shape[1], mode, hidden, length, dropout)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=5e-4)
    mask = torch.from_numpy(d["masks"]["train"][tr])
    y = torch.from_numpy(d["y"][tr]).float()
    weight = (y[mask] == 0).sum() / (y[mask] == 1).sum()
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=weight)
    xt, et, tt = torch.from_numpy(xt), torch.from_numpy(et), torch.from_numpy(d["t"][tr])
    st = torch.from_numpy(seq[:train_end + 1])
    val_mask = d["masks"]["val"][va]
    best, history = -1.0, []
    for epoch in range(epochs):
        net.train()
        opt.zero_grad()
        loss = loss_fn(net(xt, et, tt, st)[mask], y[mask])
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite temporal loss")
        loss.backward()
        opt.step()
        p = score(net, xv, ev, d["t"][va], seq)[val_mask]
        ap = float(average_precision_score(d["y"][va][val_mask], p))
        history.append({"epoch": epoch, "loss": float(loss.detach()), "val_pr_auc": ap})
        if ap > best:
            best, best_epoch = ap, epoch
            state = {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    final_seq = step_sequences(x, d["t"], int(d["t"].max()), length)
    return net, score(net, x, d["edges"], d["t"], final_seq), {"best_epoch": best_epoch, "history": history}


def predict_temporal(path, raw, edges, steps, history_raw, history_steps):
    ck = torch.load(path, weights_only=True)
    meta, cfg = ck["meta"], ck["meta"]["config"]
    if raw.shape[1] != meta["n_input_columns"] or history_raw.shape[1] != meta["n_input_columns"]:
        raise ValueError("feature schema mismatch")
    n = meta["n_features"]
    mean, std = np.array(meta["scaler_mean"]), np.array(meta["scaler_std"])
    x = scale(raw[:, :n], mean, std)
    hist = scale(history_raw[:, :n], mean, std)
    seq = step_sequences(hist, history_steps, int(steps.max()), cfg["length"])
    net = FusionNet(n, meta["kind"], **cfg)
    net.load_state_dict(ck["state_dict"])
    scores = score(net, x, edges, steps, seq)
    cal = meta["calibrator"]
    return {"score": scores, "flagged": scores >= meta["threshold"],
            "probability": platt(scores, cal) if cal else None, "meta": meta}
