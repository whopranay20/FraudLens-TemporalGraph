"""Check real label and edge files (no features needed): python scripts/verify_graph.py DIR
Time step is INFERRED from weakly connected components in file order."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
sys.path.insert(0, str(Path(__file__).parents[1]))
from causal_graph.data import FILES, sha256

def check(root):
    root = Path(root)
    c = pd.read_csv(root / FILES[1], dtype={"class": str}); e = pd.read_csv(root / FILES[2])
    pos = pd.Series(np.arange(len(c)), index=c.txId)
    s, d = pos.reindex(e.txId1).to_numpy(), pos.reindex(e.txId2).to_numpy()
    assert not (np.isnan(s).any() or np.isnan(d).any()), "edge to missing node"
    s, d = s.astype(int), d.astype(int)
    a = coo_matrix((np.ones(len(s)), (s, d)), shape=(len(c), len(c)))
    n, comp = connected_components(a, connection="weak")
    step = pd.factorize(comp)[0] + 1
    def counts(m):
        v = c["class"][m]
        return {"nodes": int(m.sum()), "illicit": int((v == "1").sum()), "licit": int((v == "2").sum()), "unknown": int((v == "unknown").sum())}
    return {"nodes": len(c), "edges": len(e), "labels": c["class"].value_counts().to_dict(),
        "duplicate_ids": int(c.txId.duplicated().sum()), "duplicate_edges": int(e.duplicated().sum()),
        "self_loops": int((s == d).sum()), "reciprocal_edges": len(set(zip(s, d)) & set(zip(d, s))),
        "weak_components": int(n), "components_contiguous_in_file": bool(1 + (np.diff(step) != 0).sum() == n),
        "acyclic": bool(connected_components(a, connection="strong")[0] == len(c) and not (s == d).any()),
        "nodes_without_in_edges": int(len(c) - len(np.unique(d))),
        "split_inferred": {k: counts(m) for k, m in (("train_1_29", step <= 29), ("val_30_34", (step > 29) & (step <= 34)), ("test_35_49", step > 34))},
        "illicit_licit_by_step_inferred": {i: [int(((step == i) & (c["class"] == v)).sum()) for v in ("1", "2")] for i in range(1, n + 1)},
        "sha256": {f: sha256(root / f) for f in FILES[1:]}}, step, np.stack([s, d])

if __name__ == "__main__":
    print(json.dumps(check(sys.argv[1])[0], indent=2))
