import shutil, tempfile, unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
import pandas as pd
from causal_graph.data import FILES, load
from causal_graph.metrics import at_k, ece, evaluate
from causal_graph.models import predict, train_gnn
from causal_graph.train import run

def fixture(root):
    """SYNTHETIC data in the Elliptic schema. Tests code paths only, never a benchmark."""
    n = 49 * 20
    ids, t = np.arange(n) + 1000, np.repeat(np.arange(1, 50), 20)
    y = np.tile(["1"] * 4 + ["2"] * 12 + ["unknown"] * 4, 49)
    f = pd.DataFrame(np.random.default_rng(0).normal(size=(n, 165)) + 0.5 * (y == "1")[:, None])
    f.insert(0, "t", t); f.insert(0, "id", ids)
    f.to_csv(Path(root) / FILES[0], index=False, header=False)
    pd.DataFrame({"txId": ids, "class": y}).to_csv(Path(root) / FILES[1], index=False)
    pd.DataFrame([(ids[i], ids[i + 1]) for i in range(n - 1) if t[i] == t[i + 1]],
                 columns=["txId1", "txId2"]).to_csv(Path(root) / FILES[2], index=False)

def edit(root, index, fn):
    path = Path(root) / FILES[index]
    header = None if index == 0 else "infer"
    fn(pd.read_csv(path, header=header, dtype={"class": str} if index == 1 else None)).to_csv(
        path, index=False, header=index != 0)

class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name); fixture(self.dir)

class DataTest(Base):
    def test_split_is_chronological_and_excludes_unknown(self):
        d = load(self.dir); m, t = d["masks"], d["t"]
        self.assertLess(t[m["train"]].max(), t[m["val"]].min())
        self.assertLess(t[m["val"]].max(), t[m["test"]].min())
        self.assertTrue(all((d["y"][v] >= 0).all() for v in m.values()))

    def test_bad_inputs_rejected(self):
        def nan(f): f.iloc[0, 5] = np.nan; return f
        def dup(f): f.iloc[1, 0] = f.iloc[0, 0]; return f
        def float_id(f): f[0] = f[0] + 0.5; return f
        def cross(e): e.loc[0] = [1000, 1979]; return e
        def loop(e): e.loc[0] = [1000, 1000]; return e
        def missing(e): e.loc[0] = [1000, 5]; return e
        def bad_label(c): c.loc[0, "class"] = "3"; return c
        def extra(c): c.loc[len(c)] = [999999, "1"]; return c
        for index, fn in [(0, nan), (0, dup), (0, float_id), (2, cross), (2, loop),
                          (2, missing), (1, bad_label), (1, extra)]:
            with self.subTest(fn.__name__):
                fixture(self.dir); edit(self.dir, index, fn)
                with self.assertRaises(ValueError):
                    load(self.dir)

    def test_scaler_ignores_later_periods(self):
        before = load(self.dir)
        def shift(f): f.loc[f[1] > 29, 2:] += 100; return f
        edit(self.dir, 0, shift)
        after = load(self.dir)
        np.testing.assert_array_equal(before["mean"], after["mean"])
        np.testing.assert_array_equal(before["std"], after["std"])

class MetricTest(unittest.TestCase):
    def test_known_values(self):
        y, p = np.array([0, 1, 1, 0]), np.array([0.1, 0.9, 0.6, 0.4])
        self.assertAlmostEqual(ece(y, p, bins=2), 0.25)
        self.assertEqual(at_k(y, p, 1)["recall_at_k"], 0.5)
        self.assertEqual(at_k(y, p, 1)["max_recall_at_k"], 0.5)

class EvaluationTest(Base):
    def test_test_labels_do_not_select_threshold_or_calibrator(self):
        d = load(self.dir)
        scores = np.linspace(0.01, 0.99, len(d["y"]))
        _, threshold, calibrator = evaluate(d, scores)
        changed = {**d, "y": d["y"].copy()}
        changed["y"][d["masks"]["test"]] ^= 1
        _, other_threshold, other_calibrator = evaluate(changed, scores)
        self.assertEqual(threshold, other_threshold)
        self.assertEqual(calibrator, other_calibrator)

class GraphTest(Base):
    def test_messages_only_flow_forward(self):
        d = load(self.dir)
        for kind in ("graphsage", "gat"):
            with self.subTest(kind):
                net, base, _ = train_gnn(d, d["x"], kind, 0, 1, 29)
                from causal_graph.models import score_gnn
                x = d["x"].copy(); x[5] += 10
                moved = ~np.isclose(score_gnn(net, x, d["edges"]), score_gnn(net, d["x"], d["edges"]), atol=1e-7)
                self.assertTrue(moved[5])
                self.assertFalse(moved[:5].any())   # predecessors unaffected
                self.assertFalse(moved[8:].any())   # beyond 2 hops and other time steps

    def test_training_ignores_test_period(self):
        a = load(self.dir); b = load(self.dir)
        later = b["t"] > 34
        b["x"], b["y"] = b["x"].copy(), b["y"].copy()
        b["x"][later] += 50; b["y"][later & (b["y"] >= 0)] ^= 1
        for kind in ("graphsage", "gat"):
            with self.subTest(kind):
                one, s1, _ = train_gnn(a, a["x"], kind, 0, 3, 29)
                two, s2, _ = train_gnn(b, b["x"], kind, 0, 3, 29)
                for k, v in one.state_dict().items():
                    np.testing.assert_array_equal(v.numpy(), two.state_dict()[k].numpy())
                np.testing.assert_array_equal(s1[~later], s2[~later])

    def test_epoch_scoring_excludes_test_nodes(self):
        from causal_graph.models import score_gnn
        d = load(self.dir)
        val_nodes = (d["t"] > 29) & (d["t"] <= 34)
        for kind in ("graphsage", "gat"):
            with self.subTest(kind):
                with patch("causal_graph.models.score_gnn", wraps=score_gnn) as score:
                    train_gnn(d, d["x"], kind, 0, 2, 29)
                self.assertEqual(len(score.call_args_list), 3)
                for call in score.call_args_list[:2]:
                    np.testing.assert_array_equal(call.args[1], d["x"][val_nodes])
                    self.assertLess(int(call.args[2].max()), int(val_nodes.sum()))
                self.assertEqual(len(score.call_args_list[-1].args[1]), len(d["x"]))

class CheckpointTest(Base):
    def test_model_selection_runs_only_requested_model(self):
        out = self.dir / "selected"
        r = run(self.dir, out, seeds=1, epochs=1, models=("logreg",))
        self.assertEqual(set(r["results"]), {"logreg_all_0", "logreg_local_0"})
        self.assertEqual(len(list(out.glob("*.joblib"))), 2)  # one selected model per feature set

    def test_every_checkpoint_reloads_with_identical_predictions(self):
        out = self.dir / "out"
        r = run(self.dir, out, seeds=1, epochs=3)
        d = load(self.dir)
        paths = sorted(out.glob("*.pt")) + sorted(out.glob("*.joblib"))
        self.assertEqual(len(paths), 10)
        for path in paths:
            with self.subTest(path.name):
                got = predict(path, d["raw"], d["edges"])
                np.testing.assert_allclose(got["score"], np.load(out / f"{path.stem}_scores.npz")["score"], rtol=1e-6)
                for key in ("config", "feature_names", "split", "seed", "data_sha256", "versions"):
                    self.assertIn(key, got["meta"])
                self.assertEqual(int((got["flagged"] & d["masks"]["test"] & (d["y"] == 1)).sum()),
                                 r["results"][path.stem]["confusion_tn_fp_fn_tp"][3])
        with self.assertRaises(ValueError):
            predict(paths[0], d["raw"][:, :10], d["edges"])

if __name__ == "__main__":
    unittest.main()
