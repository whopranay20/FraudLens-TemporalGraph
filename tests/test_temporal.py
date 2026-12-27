import unittest
import numpy as np
from causal_graph.temporal import MODES, step_sequences, train_temporal


class TemporalTest(unittest.TestCase):
    def test_prefix_and_padding(self):
        x = np.arange(24, dtype=np.float32).reshape(8, 3)
        t = np.repeat(np.arange(1, 5), 2)
        a = step_sequences(x, t, 4, length=2)
        changed = x.copy()
        changed[t > 2] += 100
        b = step_sequences(changed, t, 4, length=2)
        np.testing.assert_array_equal(a[:3], b[:3])
        np.testing.assert_array_equal(a[1, 0], np.zeros(3))
        np.testing.assert_array_equal(a[3, 0], x[t == 2].mean(0))

    def test_modes_ignore_test_features(self):
        t = np.repeat(np.arange(1, 5), 4)
        x = np.random.default_rng(0).normal(size=(16, 3)).astype(np.float32)
        y = np.tile([0, 1, -1, 0], 4)
        edges = np.array([(i, i+1) for i in range(16) if i % 4 != 3], dtype=np.int64).T
        masks = {"train": (t <= 2) & (y >= 0), "val": (t == 3) & (y >= 0),
                 "test": (t == 4) & (y >= 0)}
        d = {"t": t, "y": y, "edges": edges, "masks": masks,
             "report": {"split": {"train_end": 2, "val_end": 3}}}
        for mode in MODES:
            with self.subTest(mode=mode):
                one, scores, _ = train_temporal(d, x, mode, 0, 2, hidden=4, length=2)
                changed = x.copy()
                changed[t == 4] += 100
                two, other, _ = train_temporal(d, changed, mode, 0, 2, hidden=4, length=2)
                for key, value in one.state_dict().items():
                    np.testing.assert_array_equal(value.numpy(), two.state_dict()[key].numpy())
                np.testing.assert_array_equal(scores[t < 4], other[t < 4])
