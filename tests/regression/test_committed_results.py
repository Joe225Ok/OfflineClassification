"""The committed result tables in data/results/ must still agree with the code's rules.

These tests need no raw data. If a change to the code changes a rule (for example the precision bound or the gate
budget), the committed tables no longer match and these tests fail: the results must then be rebuilt and checked.
"""
import json
import math

import numpy as np
import pandas as pd
import pytest

from k_plus_1.config import CATEGORIES, IDK, MODELS, OOD_BUDGET, TARGET_PRECISION, VOTES_NEEDED
from k_plus_1.models import precision_bound

from k_plus_1.config import ROOT

RESULTS = ROOT / "data" / "results"


@pytest.fixture(scope="module")
def thresholds():
    return pd.read_csv(RESULTS / "thresholds.csv")


def test_thresholds_cover_every_model_and_class(thresholds):
    assert set(thresholds["model"]) == set(MODELS)
    for _, part in thresholds.groupby("model"):
        assert sorted(part["class"]) == sorted(CATEGORIES)


def test_lower_bounds_match_the_precision_bound(thresholds):
    for _, r in thresholds.dropna(subset=["answered"]).iterrows():
        n = int(r["answered"])
        hits = round(r["precision"] * n)
        assert hits / n == pytest.approx(r["precision"], abs=1e-12), (r["model"], r["class"])
        assert precision_bound(hits, n) == pytest.approx(r["precision, lower 95%"], abs=1e-12), (r["model"], r["class"])


def test_a_class_is_answered_only_when_its_target_is_met(thresholds):
    for _, r in thresholds.iterrows():
        met = bool(r["target met"])
        assert met == math.isfinite(r["tau"]), (r["model"], r["class"])
        if met:
            assert r["precision, lower 95%"] >= TARGET_PRECISION
            assert r["answered"] >= 299  # the smallest number of answers that can reach the target


def test_temperature_is_capped_at_one(thresholds):
    assert np.allclose(thresholds["T"], np.maximum(thresholds["T fitted"], 1.0), rtol=0, atol=0)


def test_gate_keeps_its_budget():
    gate = pd.read_csv(RESULTS / "gate.csv").set_index("flagged by")
    assert gate.loc[f"majority vote ({VOTES_NEEDED} of 3)", "known validation flagged"] <= OOD_BUDGET


def test_known_traffic_shares_add_up():
    known = pd.read_csv(RESULTS / "known_traffic.csv").set_index("model")
    assert set(known.index) == set(MODELS)
    assert np.allclose(known["coverage"] + known[IDK], 1.0)


def test_selected_features_are_saved():
    sel = json.loads((RESULTS / "selected_features.json").read_text())
    assert sel["selected"] and len(set(sel["selected"])) == len(sel["selected"])
