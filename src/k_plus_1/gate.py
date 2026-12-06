"""Section 3: the OOD gate.

The gate reads the selected features (standardized with training statistics), not the model. So it flags the same
rows whatever the model says, and one gate serves all four models. Three detectors, each fitted on the full training
split:

- Mahalanobis: the distance to the nearest of the K class means with one shared covariance (Ledoit-Wolf shrinkage).
- Isolation Forest: 200 trees. The score is the negative of scikit-learn's score_samples.
- k-NN distance: the Euclidean distance to the 15th nearest training row. Identical query rows are searched once.
  When more than 200 training rows tie at the 15th distance, the distances to all training rows are computed exactly,
  so that every tied row counts. The search results are cached in data/models/.

A row is flagged if at least 2 of the 3 detectors score it over their limits. The limits use one shared quantile q for
all three detectors, on the second validation half: the lowest q at which the vote flags at most 5% of known
validation rows. Spoofing is not used here.
"""
import time

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

from .cache import cached, model_name
from . import config as C
from .cache import atomic
from .config import DETECTORS, EVAL_PARTS, K, NEIGHBOURS, OOD_BUDGET, OOD_Q_MIN, SEED, VOTES_NEEDED

SEARCH, TIE_TOL, CHUNK = 200, 1e-9, 20_000  # neighbours fetched per row; relative tolerance for a tie; rows per batch


def fit_mahalanobis(Xf, yf):
    means = np.stack([Xf[yf == c].mean(axis=0) for c in range(K)])
    return {"means": means, "precision": LedoitWolf(assume_centered=True).fit(Xf - means[yf]).precision_}


def mahalanobis(det, Xq):
    return np.min([(((Xq - mu) @ det["precision"]) * (Xq - mu)).sum(axis=1) for mu in det["means"]], axis=0)


class Detectors:
    """The three fitted detectors of the gate, on the scaled training rows."""

    def __init__(self, X_train, y_train, selected):
        t0 = time.time()
        self.X_train, self.y_train = X_train, y_train
        self.maha = fit_mahalanobis(X_train, y_train)
        self.forest = cached(model_name("gate_forest", selected),
                             lambda: IsolationForest(n_estimators=200, random_state=SEED, n_jobs=-1).fit(X_train))
        self.nn = NearestNeighbors(n_jobs=-1).fit(X_train)
        print(f"detectors fitted in {time.time() - t0:.0f}s")

    def knn_search_unique(self, Xq):
        """Distance to the 15th nearest training row, and the share of each class among the 15 nearest training rows.
        When several training rows are exactly as far as the 15th, all of them count, so the shares do not depend on
        which of the tied rows the search returns (duplicates make such ties common). Returns (distance, shares, rows
        that needed an exact search because all SEARCH fetched neighbours tied)."""
        X_train, y_train = self.X_train, self.y_train
        d15, counts, wide = np.empty(len(Xq)), np.zeros((len(Xq), K)), 0
        for start in range(0, len(Xq), CHUNK):
            Xc = Xq[start:start + CHUNK]
            dist, idx = self.nn.kneighbors(Xc, n_neighbors=SEARCH)
            edge = dist[:, NEIGHBOURS - 1] * (1 + TIE_TOL) + TIE_TOL
            within, labels = dist <= edge[:, None], y_train[idx]
            cnt = np.stack([((labels == c) & within).sum(axis=1) for c in range(K)], axis=1).astype(float)
            for j in np.nonzero(within[:, -1])[0]:  # every fetched neighbour ties: count all training rows within the edge
                # Exact distances to all training rows. A radius search can miss the tied rows, because the fast
                # Euclidean formula rounds differently when feature values are large.
                exact = np.sqrt(((X_train - Xc[j]) ** 2).sum(axis=1))
                dist[j, NEIGHBOURS - 1] = np.partition(exact, NEIGHBOURS - 1)[NEIGHBOURS - 1]
                found = exact <= dist[j, NEIGHBOURS - 1] * (1 + TIE_TOL) + TIE_TOL
                cnt[j] = np.bincount(y_train[found], minlength=K)
                wide += 1
            d15[start:start + CHUNK], counts[start:start + CHUNK] = dist[:, NEIGHBOURS - 1], cnt
        assert (counts.sum(axis=1) >= NEIGHBOURS).all(), "a row has fewer than 15 neighbours counted"
        return d15, counts / counts.sum(axis=1, keepdims=True), wide

    def knn_search(self, Xq):
        """knn_search_unique on the distinct rows of Xq, mapped back to every row."""
        uniq, inverse = np.unique(Xq, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        d15, shares, wide = self.knn_search_unique(uniq)
        return d15[inverse], shares[inverse], wide

    def score(self, d, Xq):
        """Score of detector d on scaled rows. Higher means more unusual."""
        if d == "Mahalanobis":
            return mahalanobis(self.maha, Xq)
        if d == "Isolation Forest":
            return -self.forest.score_samples(Xq)
        return self.knn_search(Xq)[0]


def part_scores(det, X, selected):
    """Detector scores of every evaluated part. The 15th-neighbour distances (and the k-NN class shares, not used since
    k-NN is not a model) are cached."""
    neigh_path = C.MODEL_DIR / f"{model_name('neighbours', selected)}.npz"
    t0 = time.time()
    if neigh_path.exists():
        saved = np.load(neigh_path)
        neigh = {p: (saved[f"{p}_d15"], saved[f"{p}_shares"]) for p in EVAL_PARTS}
    else:
        found = {}
        for p in EVAL_PARTS:
            found[p] = det.knn_search(X[p])
            print(f"k-NN search {p}: {time.time() - t0:.0f}s")
        print("distinct rows whose 200 fetched neighbours all tied (exact search):", {p: f[2] for p, f in found.items()})
        neigh = {p: f[:2] for p, f in found.items()}
        with atomic(neigh_path) as tmp, open(tmp, "wb") as f:  # a file object: np.savez adds no extension
            np.savez(f, **{f"{p}_{k}": a for p in EVAL_PARTS for k, a in zip(("d15", "shares"), neigh[p])})
    score = {p: {"Mahalanobis": det.score("Mahalanobis", X[p]), "Isolation Forest": det.score("Isolation Forest", X[p]),
                 "k-NN distance": neigh[p][0]} for p in EVAL_PARTS}
    print(f"detector scores in {time.time() - t0:.0f}s")
    return score


def gate_flags(scores, gate):
    """Flag a row if at least gate["votes"] of the detectors in gate["limits"] score it over their limits."""
    return np.sum([scores[d] > lim for d, lim in gate["limits"].items()], axis=0) >= gate["votes"]


def vote_limits(scores, budget=OOD_BUDGET):
    """One shared quantile q of each detector's known validation scores: the lowest q (bisection, at least OOD_Q_MIN)
    at which the vote flags at most `budget` of these rows."""
    def at(q):
        lim = {d: float(np.quantile(scores[d], q)) for d in DETECTORS}
        return lim, gate_flags(scores, {"limits": lim, "votes": VOTES_NEEDED}).mean()

    lo, hi = OOD_Q_MIN, 1.0
    for _ in range(25):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if at(mid)[1] <= budget else (mid, hi)
    return at(hi)[0], hi


def auroc(neg, pos):
    """AUROC of a score that should be higher on `pos` than on `neg`."""
    if not len(neg) or not len(pos):
        return np.nan
    return roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos])


def set_gate(score):
    """The vote and its limits, set on the second validation half. Returns (the gate, its table)."""
    limits, q = vote_limits(score["thr"])
    vote = {"name": "majority vote", "limits": limits, "votes": VOTES_NEEDED, "quantile": q}
    alone = {d: score["thr"][d] > vote["limits"][d] for d in DETECTORS}
    gate_table = pd.DataFrame([{"flagged by": d, "limit": vote["limits"][d], "known validation flagged": alone[d].mean()}
                               for d in DETECTORS] +
                              [{"flagged by": f"majority vote ({VOTES_NEEDED} of 3)", "limit": np.nan,
                                "known validation flagged": gate_flags(score["thr"], vote).mean()}]).set_index("flagged by")
    n_flags = np.sum(list(alone.values()), axis=0)
    print(f"limits at quantile {q:.4f} of each detector's known validation scores")
    print("share of known validation rows flagged by 0, 1, 2, 3 detectors:",
          {k: round(float((n_flags == k).mean()), 4) for k in range(4)})
    print("pairs flagged together:", {f"{a} & {b}": round(float((alone[a] & alone[b]).mean()), 4)
                                      for i, a in enumerate(DETECTORS) for b in DETECTORS[i + 1:]})
    return vote, gate_table
