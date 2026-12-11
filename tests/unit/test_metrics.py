"""Result metrics (k_plus_1.metrics)."""
import numpy as np
import pytest

from k_plus_1.config import BENIGN, IDK, K
from k_plus_1.metrics import at_rate, bootstrap, calibration, ceiling, group_row, known_metrics, rate


def test_rate():
    hit = np.array([True, False, True, True])
    assert rate(hit, np.array([True, True, False, False])) == 0.5
    assert np.isnan(rate(hit, np.zeros(4, bool)))


def test_at_rate_is_bayes_rule():
    # 90% of the class is caught, 1% of the others is wrongly given the answer, the class is 1% of traffic
    assert at_rate(0.9, 0.01, 0.01) == pytest.approx(0.009 / (0.009 + 0.0099))
    assert at_rate(1.0, 0.0, 0.5) == 1.0
    assert np.isnan(at_rate(0.0, 0.0, 0.5))


def test_known_metrics_by_hand():
    #            benign benign  DDoS  DDoS  DoS
    y = np.array([0,     0,     1,    1,    2])
    d = np.array([0,     K,     0,    1,    2])  # one "I do not know", one attack called benign
    r = known_metrics(d, y, answered=[0, 1, 2])
    assert r["coverage"] == pytest.approx(4 / 5)
    assert r["accuracy when answering"] == pytest.approx(3 / 4)
    assert r["attacks called benign"] == pytest.approx(1 / 3)
    assert r["benign called attack"] == 0.0
    assert r["benign answer precision"] == pytest.approx(1 / 2)
    assert r["attack answer precision"] == 1.0
    assert r[IDK] == pytest.approx(1 / 5)


def test_group_row():
    y_class = 1
    d = np.array([1, 1, K, BENIGN, 3])
    r = group_row(d, None, y_class)
    assert r["right class"] == pytest.approx(2 / 5)
    assert r[IDK] == pytest.approx(1 / 5)
    assert r["called Benign"] == pytest.approx(1 / 5)
    assert r["another class"] == pytest.approx(1 / 5)
    # one wrong answer each for Benign and Recon: a tie, which np.argmax gives to the lower class number (Benign)
    assert r["most common wrong class"] == "Benign"
    assert group_row(np.array([1, 3, 3, BENIGN]), None, y_class)["most common wrong class"] == "Recon"


def test_calibration_of_perfect_answers():
    y = np.arange(K)
    r = calibration(np.eye(K), y)
    assert r["ECE (top label)"] == 0.0 and r["Brier"] == 0.0 and r["NLL"] == pytest.approx(0.0, abs=1e-12)


def test_calibration_of_uniform_answers():
    y = np.arange(K)
    r = calibration(np.full((K, K), 1 / K), y)
    assert r["NLL"] == pytest.approx(np.log(K))
    # every top answer is class 0 with confidence 1/K, and class 0 is right for 1 row in K: calibrated
    assert r["ECE (top label)"] == pytest.approx(0.0)


def test_calibration_of_underconfident_answers():
    """Confidence 1/K, but every top answer (class 0) is right: the gap is 1 - 1/K."""
    r = calibration(np.full((K, K), 1 / K), np.zeros(K, int))
    assert r["ECE (top label)"] == pytest.approx(1 - 1 / K)


def test_ceiling_gives_each_group_its_majority_class():
    keys = np.array([1, 1, 1, 2, 2])
    y = np.array([0, 0, 3, 4, 4])
    acc = ceiling(keys, y)
    assert acc == pytest.approx(4 / 5)  # one row of group 1 cannot be told apart from the others


def test_ceiling_tie_goes_to_the_attack_class():
    acc = ceiling(np.array([7, 7]), np.array([BENIGN, 2]))
    assert acc == 0.5


def test_bootstrap_intervals_contain_the_value():
    rng = np.random.default_rng(0)
    y = rng.integers(0, K, 2000)
    d = np.where(rng.random(2000) < 0.9, y, K)
    ci = bootstrap(d, y)
    lo, hi = ci["coverage"]
    assert lo <= (d < K).mean() <= hi
    assert ci["accuracy when answering"] == (1.0, 1.0)
