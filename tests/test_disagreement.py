import numpy as np
from causal_graph.metrics import disagreement_cutoff, best_f1_threshold


def test_disagreement_cutoff_uses_validation_only():
    probabilities = np.array([[0.1, 0.2, 0.3, 0.4], [0.2, 0.4, 0.7, 0.9]])
    validation = np.array([True, True, False, False])
    before = disagreement_cutoff(probabilities, validation)
    probabilities[:, ~validation] = [[0.0, 0.0], [1.0, 1.0]]
    assert disagreement_cutoff(probabilities, validation) == before
    assert 0 <= best_f1_threshold(np.array([0, 1]), np.array([0.1, 0.9])) <= 1
