"""Model definitions, GNN training and self-describing checkpoints."""
import joblib
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch_geometric.nn import GATConv, SAGEConv
from .data import scale
from .metrics import platt

CONVS = {"graphsage": SAGEConv, "gat": GATConv}
GNN_CONFIG = {"hidden": 64, "layers": 2, "dropout": 0.3, "lr": 0.01, "weight_decay": 5e-4}

class GNN(torch.nn.Module):
    """Messages flow source -> target: a node aggregates from its predecessors only."""
    def __init__(self, kind, n_features, hidden, dropout, **_):
        super().__init__()
        self.a, self.b = CONVS[kind](n_features, hidden), CONVS[kind](hidden, 1)
        self.dropout = dropout

    def forward(self, x, edges):
        h = torch.dropout(torch.relu(self.a(x, edges)), self.dropout, self.training)
        return self.b(h, edges).squeeze(-1)

def score_gnn(net, x, edges):
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(torch.from_numpy(x), torch.from_numpy(edges))).numpy()

def induced_graph(x, edges, keep):
    """Select nodes and remap edges with both endpoints in the selected graph."""
    index = np.full(len(keep), -1, dtype=np.int64)
    index[keep] = np.arange(int(keep.sum()))
    edge_mask = keep[edges[0]] & keep[edges[1]]
    return x[keep], index[edges[:, edge_mask]]

def train_gnn(d, x, kind, seed, epochs, train_end):
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    # Gradients see only the induced training-period subgraph.
    keep = d["t"] <= train_end
    x_train, e_train = induced_graph(x, d["edges"], keep)
    xtr, etr = torch.from_numpy(x_train), torch.from_numpy(e_train)
    ytr = torch.from_numpy(d["y"][keep]).float()
    m = torch.from_numpy(d["masks"]["train"][keep])
    va = d["masks"]["val"]
    # Include unlabelled validation nodes for messages, without exposing test nodes.
    val_nodes = (d["t"] > train_end) & (d["t"] <= d["report"]["split"]["val_end"])
    xval, eval_edges = induced_graph(x, d["edges"], val_nodes)
    val_known = va[val_nodes]
    yval = d["y"][val_nodes][val_known]
    net = GNN(kind, x.shape[1], **GNN_CONFIG)
    opt = torch.optim.Adam(net.parameters(), lr=GNN_CONFIG["lr"], weight_decay=GNN_CONFIG["weight_decay"])
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=(ytr[m] == 0).sum() / (ytr[m] == 1).sum())
    best, log = -1.0, []
    for epoch in range(epochs):
        net.train(); opt.zero_grad()
        loss = loss_fn(net(xtr, etr)[m], ytr[m])
        if not torch.isfinite(loss):
            raise RuntimeError(f"{kind}: non-finite loss at epoch {epoch}")
        loss.backward(); opt.step()
        p = score_gnn(net, xval, eval_edges)
        ap = float(average_precision_score(yval, p[val_known]))
        log.append({"epoch": epoch, "loss": loss.item(), "val_pr_auc": ap})
        if ap > best:
            best, best_epoch = ap, epoch
            state = {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    # Score the complete graph only after validation has selected the checkpoint.
    scores = score_gnn(net, x, d["edges"])
    return net, scores, {"best_epoch": best_epoch, "history": log}

def save(path, model, meta, mean, std):
    n = meta["n_features"]
    meta = {**meta, "scaler_mean": mean[:n].tolist(), "scaler_std": std[:n].tolist()}
    if meta["kind"] in CONVS:
        torch.save({"meta": meta, "state_dict": model.state_dict()}, f"{path}.pt")
    else:
        joblib.dump({"meta": meta, "model": model}, f"{path}.joblib")

def predict(path, raw, edges=None):
    """raw: unscaled features (all 165). Load only trusted .joblib files (pickle)."""
    is_gnn = str(path).endswith(".pt")
    ck = torch.load(path, weights_only=True) if is_gnn else joblib.load(path)
    meta = ck["meta"]
    if raw.shape[1] != meta["n_input_columns"]:
        raise ValueError("feature schema mismatch")
    x = scale(raw[:, :meta["n_features"]], np.array(meta["scaler_mean"]), np.array(meta["scaler_std"]))
    if is_gnn:
        if edges is None:
            raise ValueError("GNN inference needs edges")
        net = GNN(meta["kind"], meta["n_features"], **meta["config"])
        net.load_state_dict(ck["state_dict"])
        score = score_gnn(net, x, edges)
    elif meta["kind"] == "iforest":
        score = -ck["model"].score_samples(x)
    else:
        score = ck["model"].predict_proba(x)[:, 1]
    cal = meta["calibrator"]
    return {"score": score, "flagged": score >= meta["threshold"],
            "probability": platt(score, cal) if cal else None, "meta": meta}
