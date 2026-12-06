"""The three fitted detectors of the gate together: the Isolation Forest (cached to disk), the k-NN search with its
tie handling, and the Mahalanobis distance (k_plus_1.gate.Detectors)."""
import numpy as np
import pytest

from k_plus_1.config import DETECTORS, K, NEIGHBOURS
from k_plus_1.gate import Detectors


def training_rows(rng, n_per_class=40):
    X = np.vstack([rng.normal(loc=3 * c, size=(n_per_class, 2)) for c in range(K)])
    y = np.repeat(np.arange(K), n_per_class)
    return X, y


def test_knn_distance_is_the_15th_nearest(tmp_outputs):
    rng = np.random.default_rng(0)
    X, y = training_rows(rng)
    det = Detectors(X, y, ["a", "b"])
    Xq = rng.normal(scale=5, size=(30, 2))
    d15, shares, wide = det.knn_search(Xq)
    brute = np.sort(np.sqrt(((Xq[:, None, :] - X[None]) ** 2).sum(axis=2)), axis=1)[:, NEIGHBOURS - 1]
    assert d15 == pytest.approx(brute)
    assert shares.sum(axis=1) == pytest.approx(np.ones(len(Xq)))
    assert wide == 0
    # the model file of the Isolation Forest went to the temporary folder
    assert list(tmp_outputs.glob("gate_forest_*.joblib"))


def test_knn_counts_every_tied_row(tmp_outputs):
    """300 identical training rows, half class 0 and half class 1: all are tied at distance 0, more than the 200
    fetched, so the exact search must count all of them and give equal shares."""
    rng = np.random.default_rng(1)
    X, y = training_rows(rng)
    X = np.vstack([X, np.zeros((300, 2))])
    y = np.r_[y, np.zeros(150, int), np.ones(150, int)]
    det = Detectors(X, y, ["a", "b"])
    d15, shares, wide = det.knn_search(np.zeros((3, 2)))  # three copies of the same query row
    assert wide == 1  # the distinct row was searched once
    assert d15.tolist() == [0.0, 0.0, 0.0]
    zeros_at_origin = (np.abs(X).sum(axis=1) == 0)
    expected = np.bincount(y[zeros_at_origin], minlength=K) / zeros_at_origin.sum()
    assert shares == pytest.approx(np.tile(expected, (3, 1)))


def test_detector_scores_are_higher_far_away(tmp_outputs):
    rng = np.random.default_rng(2)
    X, y = training_rows(rng)
    det = Detectors(X, y, ["a", "b"])
    near, far = X[:5], X[:5] + 100
    for d in DETECTORS:
        assert (det.score(d, far) > det.score(d, near)).all(), d
