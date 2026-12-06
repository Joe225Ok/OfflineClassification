"""The per-class thresholds and the answer rule (k_plus_1.models)."""
import math

import numpy as np
import pytest
from scipy.special import softmax
from sklearn.neural_network import MLPClassifier

from k_plus_1.config import K, PROB_EPS
from k_plus_1.models import decide, log_of, mlp_logits, nll, precision_bound, tune_thresholds


# ------------------------------------------------------------------------------------------------- precision_bound
@pytest.mark.parametrize("n", [1, 10, 298, 299, 1000])
def test_bound_all_right_is_closed_form(n):
    """With all n answers right, the one-sided 95% Clopper-Pearson bound is 0.05 ** (1 / n)."""
    assert precision_bound(n, n) == pytest.approx(0.05 ** (1 / n), rel=1e-12)


def test_299_is_the_smallest_all_right_count_that_reaches_99_percent():
    assert precision_bound(299, 299) >= 0.99
    assert precision_bound(298, 298) < 0.99
    assert math.ceil(math.log(0.05) / math.log(0.99)) == 299


def test_one_wrong_answer_needs_473_answers():
    assert precision_bound(472, 473) >= 0.99
    assert precision_bound(471, 472) < 0.99


def test_bound_is_zero_without_answers_or_hits():
    assert precision_bound(0, 0) == 0.0
    assert precision_bound(0, 50) == 0.0


def test_bound_is_below_the_observed_precision():
    for hits, n in [(9, 10), (95, 100), (990, 1000)]:
        assert precision_bound(hits, n) < hits / n


# ------------------------------------------------------------------------------------------------- tune_thresholds
def one_hot_rows(c, n, conf):
    """n rows whose top class is c with probability conf (the rest spread evenly)."""
    p = np.full((n, K), (1 - conf) / (K - 1))
    p[:, c] = conf
    return p


def test_threshold_met_for_a_class_with_enough_right_answers():
    p = one_hot_rows(0, 400, 0.9)
    y = np.zeros(400, int)
    rows = tune_thresholds(p, y)
    r = rows[0]
    assert r["target met"] and r["answered"] == 400 and r["precision"] == 1.0
    assert r["tau"] == 0.0  # the lowest cut-off already meets the target
    assert r["precision, lower 95%"] == pytest.approx(0.05 ** (1 / 400))


def test_threshold_not_met_with_too_few_answers():
    p = one_hot_rows(1, 100, 0.9)
    y = np.ones(100, int)
    r = tune_thresholds(p, y)[1]
    assert not r["target met"] and r["tau"] == np.inf
    # recorded for the report: the best observed precision
    assert r["answered"] == 100 and r["precision"] == 1.0


def test_threshold_rises_above_the_wrong_answers():
    """300 right rows at P = 0.95 and 50 wrong rows at P = 0.6: only a cut-off above 0.6 meets the target."""
    p = np.vstack([one_hot_rows(2, 300, 0.95), one_hot_rows(2, 50, 0.6)])
    y = np.r_[np.full(300, 2), np.full(50, 3)]
    r = tune_thresholds(p, y)[2]
    assert r["target met"] and 0.6 < r["tau"] <= 0.95
    assert r["answered"] == 300


def test_class_never_on_top_is_not_answered():
    r = tune_thresholds(one_hot_rows(0, 400, 0.9), np.zeros(400, int))[5]
    assert r["tau"] == np.inf and not r["target met"] and "answered" not in r


# --------------------------------------------------------------------------------------------------------- decide
def test_decide():
    p = np.array([[0.9, 0.1, 0, 0, 0, 0],   # above its threshold -> class 0
                  [0.6, 0.4, 0, 0, 0, 0],   # below its threshold -> I do not know
                  [0.1, 0.9, 0, 0, 0, 0],   # class 1 is never answered -> I do not know
                  [0.95, 0.05, 0, 0, 0, 0]])  # flagged by the gate -> I do not know
    tau = np.array([0.7, np.inf, 0.5, 0.5, 0.5, 0.5])
    flags = np.array([False, False, False, True])
    assert decide(p, flags, tau).tolist() == [0, K, K, K]


# ---------------------------------------------------------------------------------------------- logits and losses
def test_nll_of_uniform_logits_is_log_k():
    assert nll(np.zeros((5, K)), np.arange(5)) == pytest.approx(math.log(K))


def test_log_of_clips_zero_probabilities():
    out = log_of(np.array([0.0, 1.0, 0.5]))
    assert out.tolist() == pytest.approx([math.log(PROB_EPS), 0.0, math.log(0.5)])


def test_mlp_logits_match_predict_proba():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 4))
    y = np.arange(300) % K
    mlp = MLPClassifier(hidden_layer_sizes=(8, 5), max_iter=30, random_state=0).fit(X, y)
    assert np.allclose(softmax(mlp_logits(mlp, X), axis=1), mlp.predict_proba(X))
