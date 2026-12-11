"""Sections 3 to 9 of the pipeline together, on small synthetic data: the gate, the four models with their temperature
and thresholds, the deployment path, every result table and the figures. The steps are called in the same order as
k_plus_1.pipeline.run. Sections 1 and 2 (raw files and feature selection) need the real dataset and are not run here.
"""
import matplotlib

matplotlib.use("Agg")  # no screen in CI

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from k_plus_1 import metrics, plots  # noqa: E402
from k_plus_1.config import CATEGORIES, EVAL_PARTS, IDK, K, MODELS, OOD_BUDGET  # noqa: E402
from k_plus_1.gate import Detectors, gate_flags, part_scores, set_gate  # noqa: E402
from k_plus_1.models import answers, build_system, fit_models, infer  # noqa: E402

SELECTED = ["f0", "f1", "f2", "f3"]
ROWS = {"train": 500, "cal": 200, "thr": 500, "test": 200}


def frame(rng, per_class, center_of):
    """per_class rows per class. Class c sits around center_of(c) in the 4 features."""
    parts = []
    for c in range(K):
        X = rng.normal(loc=center_of(c), scale=0.5, size=(per_class, len(SELECTED)))
        parts.append(pd.DataFrame(X, columns=SELECTED).assign(y=c, category=CATEGORIES[c], Label=f"{CATEGORIES[c]}-a"))
    f = pd.concat(parts, ignore_index=True)
    f["hash"] = pd.util.hash_pandas_object(f[SELECTED].round(1), index=False).to_numpy()
    return f


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    from k_plus_1 import config as C
    folder = tmp_path_factory.mktemp("core")
    saved = C.MODEL_DIR
    C.MODEL_DIR = folder  # module-scoped run: set by hand (the autouse fixture is per test)
    try:
        rng = np.random.default_rng(0)
        center = lambda c: np.eye(len(SELECTED))[c % len(SELECTED)] * 8 + (c // len(SELECTED)) * 8  # noqa: E731
        frames = {p: frame(rng, n, center) for p, n in ROWS.items()}
        spoof = pd.DataFrame(rng.normal(loc=-30, scale=0.5, size=(300, len(SELECTED))), columns=SELECTED)
        frames["spoofing"] = spoof.assign(y=-1, category="Spoofing", Label="Spoofing-a")

        scaler = StandardScaler().fit(frames["train"][SELECTED])
        X = {p: scaler.transform(f[SELECTED]) for p, f in frames.items()}
        Y = {p: f["y"].to_numpy() for p, f in frames.items()}
        det = Detectors(X["train"], Y["train"], SELECTED)
        score = part_scores(det, X, SELECTED)
        vote, gate_table = set_gate(score)
        flags = {p: gate_flags(score[p], vote) for p in EVAL_PARTS}
        logits_fn, _ = fit_models(X["train"], Y["train"], X["thr"], SELECTED)
        systems = {m: build_system(m, logits_fn, X, Y, flags) for m in MODELS}
        yield {"frames": frames, "X": X, "Y": Y, "det": det, "score": score, "vote": vote, "gate_table": gate_table,
               "flags": flags, "logits_fn": logits_fn, "systems": systems, "scaler": scaler, "folder": folder}
    finally:
        C.MODEL_DIR = saved


def test_gate_keeps_the_budget_and_flags_the_new_attack(run):
    assert run["flags"]["thr"].mean() <= OOD_BUDGET
    assert run["flags"]["spoofing"].mean() == 1.0  # far from every known class
    # the k-NN distances and all four models were cached
    assert len(list(run["folder"].glob("*.joblib"))) == 5 and list(run["folder"].glob("neighbours_*.npz"))


def test_separated_classes_meet_the_target(run):
    for m, s in run["systems"].items():
        assert s["T"] >= 1.0, m
        assert all(r["target met"] for r in s["thresholds"]), m


def test_deployment_path_gives_the_measured_answers(run):
    test = run["frames"]["test"]
    for m, s in run["systems"].items():
        got = infer(s, test, run["scaler"], SELECTED, run["logits_fn"], run["det"], run["vote"])
        assert np.array_equal(got, answers(s, "test", run["flags"])), m


def test_result_tables(run, tmp_path):
    systems, flags, Y, frames = run["systems"], run["flags"], run["Y"], run["frames"]
    y_test = Y["test"]

    known = metrics.known_traffic(systems, y_test, flags)
    assert list(known.index) == MODELS
    assert np.allclose(known["coverage"] + known[IDK], 1.0)
    assert (known["accuracy when answering"] > 0.95).all()

    cis = metrics.bootstrap_table(systems, y_test, flags)
    for m in MODELS:
        lo, hi = cis.loc[m, "coverage"]
        assert lo <= known.loc[m, "coverage"] <= hi

    covered, per_cov = metrics.covered_tables(systems, y_test, flags)
    assert (covered["flows covered"] == (known["coverage"] * len(y_test)).round().astype(int)).all()
    assert len(per_cov) == len(MODELS) * K

    per_class, per_label = metrics.per_class_tables(systems, y_test, frames["test"]["Label"].to_numpy(), flags)
    assert ("MLP", "average across attack classes") in per_class.index
    assert len(per_label) == len(MODELS) * K

    held, mix = metrics.held_out_tables(systems, y_test, Y["spoofing"], flags)
    assert (held[IDK] == 1.0).all()  # the gate flags every Spoofing row
    assert np.allclose(mix.sum(axis=1), 1.0)

    gate_held = metrics.gate_spoofing_table(run["score"], run["vote"], flags)
    assert gate_held.iloc[-1]["Spoofing flagged"] == 1.0

    calib = metrics.calibration_table(systems, y_test, Y["thr"], flags)
    assert len(calib) == len(MODELS) * 3

    standard, confusion, all_key = metrics.standard_tables(systems, frames["test"], y_test, SELECTED, SELECTED, flags)
    assert all_key == f"all {len(SELECTED)} features"
    assert len(standard) == len(MODELS) * len(metrics.SETTINGS)
    # each setting counts every test row once per model
    assert (confusion.groupby(["setting", "model"])["rows"].sum() == len(y_test)).all()
    forced = standard.xs(metrics.SETTINGS[0], level="setting")
    assert (forced["rows answered"] == 1.0).all()
    # setting 2 scores the flows the gate lets through, setting 3 the flows that get a class: the shares must match
    gated = standard.xs(metrics.SETTINGS[1], level="setting")
    assert np.allclose(gated["rows answered"], 1 - flags["test"].mean())
    answered = standard.xs(metrics.SETTINGS[2], level="setting")
    assert np.allclose(answered.loc[MODELS, "rows answered"], known.loc[MODELS, "coverage"])

    plots.plot_gate_roc(run["score"], gate_held, tmp_path / "gates_spoofing.png")
    plots.plot_confusions(systems, y_test, len(Y["spoofing"]), flags, tmp_path)
    assert len(list(tmp_path.glob("*.png"))) == 4
