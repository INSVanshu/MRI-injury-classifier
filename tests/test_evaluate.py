import numpy as np
from src.evaluate import bootstrap_auc_ci, compute_metrics


def test_metrics_on_clean_data():
    labels = np.array([1, 1, 1, 0, 0, 0, 1, 0])
    probs = np.array([0.9, 0.8, 0.7, 0.2, 0.1, 0.3, 0.6, 0.4])
    m = compute_metrics(labels, probs)
    assert m["sensitivity"] == 1.0 and m["specificity"] == 1.0
    assert m["auc"] == 1.0


def test_bootstrap_ci_is_ordered_and_in_range():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 100)
    probs = np.clip(labels * 0.3 + rng.random(100) * 0.7, 0, 1)
    low, high = bootstrap_auc_ci(labels, probs, n_boot=200)
    assert 0.0 <= low <= high <= 1.0