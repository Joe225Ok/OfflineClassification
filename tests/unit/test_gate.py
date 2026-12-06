"""The OOD gate (k_plus_1.gate)."""
import numpy as np
import pytest

from k_plus_1.config import DETECTORS, K, VOTES_NEEDED
from k_plus_1.gate import auroc, fit_mahalanobis, gate_flags, mahalanobis, vote_limits


def test_gate_flags_two_of_three():
    scores = {"Mahalanobis": np.array([5, 5, 0, 0]), "Isolation Forest": np.array([5, 0, 5, 0]),
              "k-NN distance": np.array([5, 0, 0, 0])}
    gate = {"limits": {d: 1.0 for d in DETECTORS}, "votes": 2}
    assert gate_flags(scores, gate).tolist() == [True, False, False, False]
    scores["k-NN distance"] = np.array([0, 5, 5, 0])
    assert gate_flags(scores, gate).tolist() == [True, True, True, False]


def test_vote_limits_keep_the_budget():
    rng = np.random.default_rng(0)
    scores = {d: rng.normal(size=5000) for d in DETECTORS}
    limits, q = vote_limits(scores, budget=0.05)
    flagged = gate_flags(scores, {"limits": limits, "votes": VOTES_NEEDED}).mean()
    assert flagged <= 0.05
    assert 0.90 <= q <= 1.0
    assert set(limits) == set(DETECTORS)


def test_mahalanobis_is_the_distance_to_the_nearest_mean():
    det = {"means": np.array([[0.0, 0.0], [10.0, 0.0]]), "precision": np.eye(2)}
    Xq = np.array([[1.0, 0.0], [9.0, 2.0]])
    assert mahalanobis(det, Xq).tolist() == pytest.approx([1.0, 5.0])  # squared Euclidean with an identity matrix


def test_fit_mahalanobis_class_means():
    X = np.repeat(np.arange(K, dtype=float)[:, None], 10, axis=0) @ np.ones((1, 3))
    X += np.random.default_rng(0).normal(scale=0.01, size=X.shape)
    y = np.repeat(np.arange(K), 10)
    det = fit_mahalanobis(X, y)
    assert det["means"].shape == (K, 3)
    assert det["means"][:, 0] == pytest.approx(np.arange(K), abs=0.02)
    assert det["precision"].shape == (3, 3)


def test_auroc():
    assert auroc(np.array([0.1, 0.2]), np.array([0.8, 0.9])) == 1.0
    assert auroc(np.array([0.8, 0.9]), np.array([0.1, 0.2])) == 0.0
    assert np.isnan(auroc(np.array([]), np.array([1.0])))
