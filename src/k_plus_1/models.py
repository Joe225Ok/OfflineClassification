"""Section 4: the four models, the temperature and the per-class thresholds.

All four read the same scaled inputs, are trained on the whole training split, and give probabilities for the K
classes: MLP (256-128), XGBoost (300 rounds, depth 6), logistic regression (scikit-learn defaults) and random forest
(100 trees).

Each model gets a temperature T on its K logits, fitted on the first validation half (multi-class NLL) and capped at
T >= 1. Random forest gives probabilities, not logits: they are clipped to at least 1e-6 and their log is used. Then
one threshold per class, from the rows of the second validation half that pass the gate: for class c, the lowest
cut-off t at which the 95% lower bound (one-sided, Clopper-Pearson) on the precision of the answer "c" is at least
99%. A class whose target cannot be met is never answered.

Answer per row: "I do not know" (code K) if the gate flags it, or if the top class c has P(c) below c's threshold.
Otherwise c.
"""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from scipy.stats import beta
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

from .cache import cached, model_name
from .config import CATEGORIES, DETECTORS, EVAL_PARTS, K, MLP_HIDDEN, PROB_EPS, QUICK, SEED, TARGET_PRECISION
from .gate import gate_flags


def make_mlp():
    return MLPClassifier(hidden_layer_sizes=MLP_HIDDEN, batch_size=1024, max_iter=3 if QUICK else 50,
                         early_stopping=True, n_iter_no_change=5, random_state=SEED)


def make_xgb():
    return XGBClassifier(n_estimators=30 if QUICK else 300, max_depth=6, learning_rate=0.1, tree_method="hist",
                         n_jobs=-1, random_state=SEED)


def make_lr():
    return LogisticRegression(max_iter=200 if QUICK else 2000)


def make_rf():
    return RandomForestClassifier(n_estimators=20 if QUICK else 100, n_jobs=-1, random_state=SEED)


def mlp_logits(model, Xq):
    """The K logits of a fitted scikit-learn MLP (ReLU hidden layers, softmax output)."""
    h = Xq
    for W, b in zip(model.coefs_[:-1], model.intercepts_[:-1]):
        h = np.maximum(h @ W + b, 0)
    return h @ model.coefs_[-1] + model.intercepts_[-1]


def log_of(p):
    return np.log(np.clip(p, PROB_EPS, 1.0))


def fit_models(X_train, y_train, X_check, selected):
    """Fit (or load) the four models. Returns ({model: function giving the K logits of scaled rows}, the MLP)."""
    mlp = cached(model_name("mlp", selected), lambda: make_mlp().fit(X_train, y_train))
    xgb = cached(model_name("xgb", selected), lambda: make_xgb().fit(X_train, y_train))
    lr = cached(model_name("lr", selected), lambda: make_lr().fit(X_train, y_train))
    rf = cached(model_name("rf", selected), lambda: make_rf().fit(X_train, y_train))
    for m in (mlp, xgb, lr, rf):
        assert list(m.classes_) == list(range(K)), type(m)
    assert np.allclose(softmax(mlp_logits(mlp, X_check[:1000]), axis=1), mlp.predict_proba(X_check[:1000]))
    logits_fn = {"MLP": lambda Xq: mlp_logits(mlp, Xq),
                 "XGBoost": lambda Xq: xgb.predict(Xq, output_margin=True),
                 "logistic regression": lr.decision_function,
                 "random forest": lambda Xq: log_of(rf.predict_proba(Xq))}
    return logits_fn, mlp


def nll(z, y):
    """Mean negative log-likelihood of class y under softmax(z)."""
    return -np.mean(log_softmax(z, axis=1)[np.arange(len(y)), y])


def precision_bound(hits, n, level=0.95):
    """One-sided lower confidence bound (Clopper-Pearson) on a precision hits / n."""
    return float(beta.ppf(1 - level, hits, n - hits + 1)) if n and hits else 0.0


CUTS = 1 - np.logspace(0, -7, 201)  # 0 up to 1 - 1e-7


def tune_thresholds(p, y, target=TARGET_PRECISION):
    """Per class c, on rows that passed the gate: the lowest cut-off t such that, among rows whose top class is c with
    P(c) >= t, the 95% lower bound on the share that is class c reaches `target`. A class whose target cannot be met
    gets t = inf (never answered)."""
    top, conf = p.argmax(axis=1), p.max(axis=1)
    rows = []
    for c in range(K):
        r = {"class": CATEGORIES[c], "tau": np.inf, "target met": False}
        mine = top == c
        best = None
        for t in CUTS:
            a = mine & (conf >= t)
            n, hits = int(a.sum()), int((a & (y == c)).sum())
            if not n:
                break
            if best is None or hits / n > best[2]:
                best = (n, hits, hits / n)
            if hits / n >= target and precision_bound(hits, n) >= target:
                r.update({"tau": float(t), "answered": n, "precision": hits / n,
                          "precision, lower 95%": precision_bound(hits, n), "target met": True})
                break
        if not r["target met"] and best is not None:  # for the record: the best observed precision at any cut-off
            r.update({"answered": best[0], "precision": best[2], "precision, lower 95%": precision_bound(best[1], best[0])})
        rows.append(r)
    return rows


def decide(p, flags, tau):
    """Answer code per row: K ("I do not know") if the gate flags it or the top class is below its threshold,
    otherwise the top class."""
    top, conf = p.argmax(axis=1), p.max(axis=1)
    return np.where(flags | (conf < tau[top]), K, top)


def build_system(name, logits_fn, X, Y, flags):
    """One model with the gate: the model scores every row, the temperature is fitted on all rows of the first
    validation half, and the per-class thresholds on the rows of the second half that pass the gate."""
    z = {p: logits_fn[name](X[p]) for p in EVAL_PARTS}
    s = {"name": name, "z": z}
    s["T fitted"] = minimize_scalar(lambda T: nll(z["cal"] / T, Y["cal"]), bounds=(0.05, 20), method="bounded").x
    s["T"] = max(s["T fitted"], 1.0)
    s["p"] = {p: softmax(v / s["T"], axis=1) for p, v in z.items()}
    ok = ~flags["thr"]
    s["thresholds"] = tune_thresholds(s["p"]["thr"][ok], Y["thr"][ok])
    s["tau"] = np.array([r["tau"] for r in s["thresholds"]])
    return s


def answers(s, part, flags):
    return decide(s["p"][part], flags[part], s["tau"])


def infer(s, df, scaler, selected, logits_fn, det, vote):
    """The deployment order for new rows: scale, the model, the gate, then the per-class thresholds."""
    Xq = scaler.transform(df[selected])
    p = softmax(logits_fn[s["name"]](Xq) / s["T"], axis=1)
    flags = gate_flags({d: det.score(d, Xq) for d in DETECTORS}, vote)
    return decide(p, flags, s["tau"])
