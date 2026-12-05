"""Section 2: feature selection for the K-class task.

1. Rule-based filter (no model): constant features are dropped, then duplicates (|Spearman| > 0.99 on a 200,000-row
   training sample, going through the features in file order: a feature is dropped if it duplicates one already kept).
2. SHAP ranking: a K-class LightGBM (default settings) fit on training. Features are ranked by mean |SHAP value| over
   rows and classes on a 30,000-row validation sample. LightGBM is refit on the top k for every k, and the smallest k
   whose validation macro-F1 is within 0.001 of the best is kept.

The result is saved to selected_features.json and reused on rerun.
"""
import json
import time

import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score

from . import config as C
from .config import SEED


def make_lgbm():
    return LGBMClassifier(random_state=SEED, n_jobs=-1, verbose=-1)


def select_features(frames, features):
    """Returns (the selected features, the features dropped by the rules with the reason, the selection table)."""
    sel_path = C.OUT / "selected_features.json"
    train, val = frames["train"], pd.concat([frames["cal"], frames["thr"]], ignore_index=True)
    if sel_path.exists():
        sel = json.loads(sel_path.read_text())
        selected, dropped_by_rule = sel["selected"], sel["dropped by rule"]
        selection = pd.read_csv(C.OUT / "feature_selection.csv", index_col=0)
        print("selection loaded from", sel_path)
    else:
        t0 = time.time()
        # Step 1: constant features, then duplicates (|Spearman| > 0.99 with a feature already kept)
        dropped_by_rule = {f: "constant in training" for f in features if train[f].nunique() <= 1}
        varying = [f for f in features if f not in dropped_by_rule]
        rho = train[varying].sample(min(200_000, len(train)), random_state=SEED).corr(method="spearman").abs()
        candidates = []
        for f in varying:
            dup = rho.loc[f, candidates] if candidates else pd.Series(dtype=float)
            if len(dup) and dup.max() > 0.99:
                dropped_by_rule[f] = f"|Spearman| {dup.max():.4f} with {dup.idxmax()}"
            else:
                candidates.append(f)
        print(f"{len(features)} features -> {len(candidates)} candidates after step 1")

        # Step 2: mean |SHAP| (over rows and classes) of a K-class LightGBM, then the smallest top-k within 0.001 of
        # the best validation macro-F1
        ranker = make_lgbm().fit(train[candidates], train["y"])
        val_sub = val.sample(min(30_000, len(val)), random_state=SEED)
        sv = shap.TreeExplainer(ranker).shap_values(val_sub[candidates])
        sv = np.stack(sv, axis=-1) if isinstance(sv, list) else np.asarray(sv)  # older shap returns one array per class
        assert sv.shape[:2] == (len(val_sub), len(candidates)), sv.shape
        importance = pd.Series(np.abs(sv).reshape(len(val_sub), len(candidates), -1).mean(axis=(0, 2)), candidates)
        importance = importance.sort_values(ascending=False, kind="stable")
        curve = {}
        for k in range(1, len(importance) + 1):
            top = importance.index[:k].tolist()
            m = make_lgbm().fit(train[top], train["y"])
            curve[k] = f1_score(val["y"], m.predict(val[top]), average="macro")
            print(f"\rtop-k curve: {k}/{len(importance)}, {time.time() - t0:4.0f}s", end="")
        print()
        curve = pd.Series(curve)
        k_selected = int(curve.index[curve >= curve.max() - 0.001][0])
        selected = importance.index[:k_selected].tolist()
        selection = pd.DataFrame({"mean |SHAP|": importance, "validation macro-F1, top k": curve.set_axis(importance.index),
                                  "selected": [f in selected for f in importance.index]})
        selection.to_csv(C.OUT / "feature_selection.csv")
        sel_path.write_text(json.dumps({"selected": selected, "dropped by rule": dropped_by_rule}, indent=1))
        print(f"best validation macro-F1 {curve.max():.4f} at k={curve.idxmax()}; selected k={k_selected} "
              f"({curve[k_selected]:.4f}), in {time.time() - t0:.0f}s")

    print(f"dropped in step 1 ({len(dropped_by_rule)}):")
    for f, why in dropped_by_rule.items():
        print(f"  {f}: {why}")
    print(f"selected ({len(selected)}):", selected)
    return selected, dropped_by_rule, selection
