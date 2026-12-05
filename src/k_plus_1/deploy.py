"""Inference on new flows with the fitted system. Nothing is fitted here.

export(): collects the fitted parts the pipeline uses (selected features, scaler, the gate's three detectors and
limits, the temperature and thresholds of each model) into one bundle, data/models/deploy_k6_fe_<tag>.joblib. It
needs the cached data, the saved feature selection and the four saved models, and refuses to run without them, so
it never selects features or fits a model. The scaler, the Mahalanobis means and covariance, the k-NN index, the gate
limits, the temperatures and the thresholds are computed the way the pipeline computes them. Then the bundle is
checked against the committed thresholds and against the pipeline's answers on every test flow.

load() and answer(): read the bundle and one model, then answer new flows: the same cleaning as the training data,
the same scaling, the model with its temperature, the gate, and the per-class thresholds.
"""
import time

import joblib
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.preprocessing import StandardScaler

from . import config as C
from .cache import atomic, fs_tag, model_name
from .config import CATEGORIES, DETECTORS, EVAL_PARTS, IDK, IDENTIFIERS, K, MODELS, PROTOCOLS
from .gate import Detectors, gate_flags
from .models import decide, log_of, mlp_logits

MODEL_KIND = {"MLP": "mlp", "XGBoost": "xgb", "logistic regression": "lr", "random forest": "rf"}
FORMAT = 1  # bundle layout version


def bundle_path(selected):
    return C.MODEL_DIR / f"deploy_k{K}_fe_{fs_tag(selected)}.joblib"


def logits_of(name, model):
    """The K logits of scaled rows, as the pipeline computes them (see models.fit_models)."""
    if name == "MLP":
        return lambda Xq: mlp_logits(model, Xq)
    if name == "XGBoost":
        return lambda Xq: model.predict(Xq, output_margin=True)
    if name == "logistic regression":
        return model.decision_function
    return lambda Xq: log_of(model.predict_proba(Xq))


# --------------------------------------------------------------------------------------------------- training side
def export():
    """Build the bundle from the saved selection, the saved models and the cached data. Returns its path."""
    from . import data, features
    from .gate import part_scores, set_gate
    from .models import answers, build_system, fit_models

    if not (C.OUT / "selected_features.json").exists():
        raise SystemExit("data/results/selected_features.json is missing: run src/run_all.py first")
    frames, feature_names, _ = data.load_frames()
    selected, _, _ = features.select_features(frames, feature_names)  # loads the saved selection
    missing = [k for k in ["gate_forest", "mlp", "xgb", "lr", "rf"]
               if not (C.MODEL_DIR / f"{model_name(k, selected)}.joblib").exists()]
    missing += [] if (C.MODEL_DIR / f"{model_name('neighbours', selected)}.npz").exists() else ["neighbours"]
    if missing:
        raise SystemExit(f"saved models missing in {C.MODEL_DIR}: {missing}. Run src/run_all.py first")

    scaler = StandardScaler().fit(frames["train"][selected])
    X = {p: scaler.transform(f[selected]) for p, f in frames.items()}
    Y = {p: f["y"].to_numpy() for p, f in frames.items()}
    det = Detectors(X["train"], Y["train"], selected)  # Isolation Forest loaded, Mahalanobis and k-NN index built
    score = part_scores(det, X, selected)
    vote, _ = set_gate(score)
    flags = {p: gate_flags(score[p], vote) for p in EVAL_PARTS}
    logits_fn, _ = fit_models(X["train"], Y["train"], X["thr"], selected)  # all four loaded, none fitted
    systems = {m: build_system(m, logits_fn, X, Y, flags) for m in MODELS}

    # The bundle must match the agreed results: temperatures and thresholds as committed
    committed = pd.read_csv(C.OUT / "thresholds.csv").set_index(["model", "class"])
    for m, s in systems.items():
        assert np.isclose(committed.loc[(m, CATEGORIES[0]), "T"], s["T"], rtol=0, atol=1e-12), m
        tau = committed.loc[m].reindex(CATEGORIES)["tau"].to_numpy(dtype=float)
        assert np.array_equal(tau, s["tau"]), m

    bundle = {"format": FORMAT, "categories": CATEGORIES, "features": feature_names, "selected": selected,
              "scaler": scaler, "maha": det.maha, "nn": det.nn, "X_train": X["train"], "y_train": Y["train"],
              "gate": vote, "systems": {m: {"T": s["T"], "tau": s["tau"]} for m, s in systems.items()},
              "model_files": {m: f"{model_name(k, selected)}.joblib" for m, k in MODEL_KIND.items()},
              "forest_file": f"{model_name('gate_forest', selected)}.joblib"}
    path = bundle_path(selected)
    with atomic(path) as tmp:
        joblib.dump(bundle, tmp)
    print("bundle written to", path)

    # Check: the bundle, loaded back, gives the pipeline's gate flags and answers on every test flow, for each model.
    # The gate does not depend on the model, so it is run once (the k-NN search is the slow part).
    t0 = time.time()
    flagged = None
    for m in MODELS:
        system = load(m, path)
        Xq = system["bundle"]["scaler"].transform(frames["test"][selected])
        if flagged is None:
            flagged = gate_of(system, Xq)
            assert np.array_equal(flagged, flags["test"]), "gate flags differ"
            print(f"the bundle's gate flags the same {int(flagged.sum()):,} of {len(flagged):,} test flows "
                  f"({time.time() - t0:.0f}s)")
        got = decide(probabilities(system, Xq), flagged, system["tau"])
        assert np.array_equal(got, answers(systems[m], "test", flags)), m
        print(f"{m}: the bundle reproduces the pipeline's answers on all {len(got):,} test flows")
    return path


# -------------------------------------------------------------------------------------------------- inference side
def load(model, path=None):
    """The bundle and one fitted model, ready to answer. Nothing is fitted."""
    if model not in MODELS:
        raise SystemExit(f"unknown model {model!r}, choose one of {MODELS}")
    if path is None:
        found = sorted(C.MODEL_DIR.glob(f"deploy_k{K}_fe_*.joblib"))
        if len(found) != 1:
            raise SystemExit(f"expected one deploy bundle in {C.MODEL_DIR}, found {len(found)}. "
                             "Run src/export_model.py first")
        path = found[0]
    b = joblib.load(path)
    assert b["format"] == FORMAT and b["categories"] == CATEGORIES, "bundle made for other classes or another layout"
    det = Detectors.__new__(Detectors)  # the fitted detectors, restored without fitting anything
    det.X_train, det.y_train, det.maha, det.nn = b["X_train"], b["y_train"], b["maha"], b["nn"]
    det.forest = joblib.load(path.parent / b["forest_file"])
    fitted = joblib.load(path.parent / b["model_files"][model])
    return {"name": model, "bundle": b, "det": det, "logits": logits_of(model, fitted), **b["systems"][model]}


def prepare(df, feature_names):
    """The training cleaning rules, applied to new CICFlowMeter rows without dropping any. Returns (the cleaned
    features, a mask of rows with a value no real flow can have: negative, missing or infinite)."""
    need = [c for c in ["Flow Duration", "Flow Bytes/s", "Flow Packets/s", "Protocol"] if c not in df.columns]
    df = df.copy()
    for name, number in PROTOCOLS.items():
        if "Protocol" in df.columns:
            df[f"Protocol {name}"] = (df["Protocol"] == number).astype(np.float64)
    need += [f for f in feature_names if f not in df.columns and f not in need]
    if need:
        raise SystemExit(f"columns missing in the input: {need}")
    df.loc[df["Flow Duration"] == 0, ["Flow Bytes/s", "Flow Packets/s"]] = 0.0
    feats = df[feature_names].apply(pd.to_numeric, errors="coerce").astype(np.float64)
    values = feats.to_numpy()
    invalid = ~np.isfinite(values).all(axis=1) | (np.nan_to_num(values, nan=0.0) < 0).any(axis=1)
    return feats, invalid


def probabilities(system, Xq):
    """Class probabilities of scaled rows: the model's K logits divided by its temperature."""
    return softmax(system["logits"](Xq) / system["T"], axis=1)


def gate_of(system, Xq):
    """The gate's flag for each scaled row (2 of the 3 detectors over their limits)."""
    return gate_flags({d: system["det"].score(d, Xq) for d in DETECTORS}, system["bundle"]["gate"])


def answer_matrix(system, feats_selected):
    """Answers of cleaned rows (selected features only): codes 0..K-1 for a class, K for "I do not know"."""
    Xq = system["bundle"]["scaler"].transform(feats_selected)
    p, flagged = probabilities(system, Xq), gate_of(system, Xq)
    code = decide(p, flagged, system["tau"])
    return {"code": code, "top": p.argmax(axis=1), "p_top": p.max(axis=1), "flagged": flagged}


def answer(system, df):
    """One row per input flow: its identifiers (when present), the answer and why."""
    b = system["bundle"]
    t0 = time.time()
    feats, invalid = prepare(df, b["features"])
    out = df[[c for c in IDENTIFIERS if c in df.columns and c != "Label"]].copy()
    out["answer"], out["reason"] = IDK, "invalid values (negative, missing or infinite)"
    out["top class"], out["top probability"], out["gate flagged"] = "", np.nan, pd.array([pd.NA] * len(df), "boolean")
    ok = ~invalid
    if ok.any():
        r = answer_matrix(system, feats.loc[ok, b["selected"]])
        names = np.array(CATEGORIES + [IDK])
        out.loc[ok, "answer"] = names[r["code"]]
        out.loc[ok, "top class"] = names[r["top"]]
        out.loc[ok, "top probability"] = r["p_top"]
        out.loc[ok, "gate flagged"] = r["flagged"]
        out.loc[ok, "reason"] = np.where(r["flagged"], "the gate flags the flow as unusual",
                                         np.where(r["code"] == K, "the model is not sure (below the class threshold)",
                                                  "answered"))
    print(f"{len(df):,} flows answered with {system['name']} in {time.time() - t0:.0f}s")
    return out
