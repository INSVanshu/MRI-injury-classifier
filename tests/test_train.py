import numpy as np
from src.train import compute_metrics


def test_perfect_predictions():
    m = compute_metrics(np.array([0.9, 0.8, 0.1, 0.2]), np.array([1, 1, 0, 0]), 0.1)
    assert m["accuracy"] == 1.0
    assert m["sensitivity"] == 1.0
    assert m["specificity"] == 1.0
    assert m["auc"] == 1.0