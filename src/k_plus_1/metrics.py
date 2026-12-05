"""Sections 5 to 9: the tables measured on the test split and on the held-out Spoofing rows.

- known_traffic, bootstrap_table: section 5 (coverage, accuracy when answering, attacks called benign, precision at
  1% attacks, bootstrap 95% intervals).
- covered_tables: section 5.1 (covered flows only, averages over the answered classes).
- per_class_tables: section 6 (per class and per sub-label).
- held_out_tables: section 7 (Spoofing, the "new attack", and the gate on it).
- calibration_table: section 8 (ECE top label, Brier, NLL; raw, fitted and capped temperature).
- standard_tables: section 9 (standard metrics in three settings, MaxAcc and MaxF1 ceilings, confusion counts).
"""
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support,
                             precision_score, recall_score, roc_auc_score)

from .config import (ANSWERS, ATTACK_CATEGORIES, BENIGN, CATEGORIES, DEPLOY_RATE, DETECTORS, IDK, K, MODELS, SEED,
                     VOTES_NEEDED)
from .gate import auroc
from .models import answers, decide, tune_thresholds


def rate(hit, of):
    """Share of the rows in `of` where `hit` holds. NaN when there are none."""
    return hit[of].mean() if of.any() else np.nan


# ------------------------------------------------------------------------------------------------ 5. known traffic
def at_rate(hit_rate, false_rate, share):
    """Precision of an answer if the class it is right for made up `share` of traffic (Bayes' rule, same per-class rates)."""
    num, den = hit_rate * share, hit_rate * share + false_rate * (1 - share)
    return num / den if den > 0 else np.nan


def answered_classes(s):
    """The classes a model ever answers (their threshold target was met)."""
    return [c for c in range(K) if np.isfinite(s["tau"][c])]


def known_metrics(d, y, answered):
    att, ben = y != BENIGN, y == BENIGN
    said = d < K
    called_benign, called_attack = d == BENIGN, said & (d != BENIGN)
    r = {"rows": len(y), "coverage": said.mean(), "accuracy when answering": rate(d == y, said),
         "macro F1 when answering (answered classes)": (
             f1_score(y[said], d[said], labels=answered, average="macro", zero_division=np.nan) if said.any() else np.nan),
         "attacks called benign": rate(called_benign, att), "benign called attack": rate(called_attack, ben),
         "benign answer precision": rate(ben, called_benign), "attack answer precision": rate(att, called_attack),
         "right attack class": rate(d == y, called_attack & att), IDK: (d == K).mean()}
    r["benign answer precision at 1% attacks"] = at_rate(rate(called_benign, ben), rate(called_benign, att), 1 - DEPLOY_RATE)
    r["attack answer precision at 1% attacks"] = at_rate(rate(called_attack, att), rate(called_attack, ben), DEPLOY_RATE)
    return r


def known_traffic(systems, y_test, flags):
    return pd.DataFrame([{"model": m, **known_metrics(answers(s, "test", flags), y_test, answered_classes(s))}
                         for m, s in systems.items()]).set_index("model")


def bootstrap(d, y, n_boot=200):
    """95% intervals for the main rates, resampling rows (Poisson weights)."""
    said, att = d < K, y != BENIGN
    g = np.stack([np.ones(len(y)), said, said & (d == y), att, att & (d == BENIGN), d == BENIGN,
                  (d == BENIGN) & ~att], axis=1).astype(float)
    rng = np.random.default_rng(SEED)
    s = np.stack([rng.poisson(1.0, len(g)) @ g for _ in range(n_boot)])
    with np.errstate(invalid="ignore", divide="ignore"):
        stats = {"coverage": s[:, 1] / s[:, 0], "accuracy when answering": s[:, 2] / s[:, 1],
                 "attacks called benign": s[:, 4] / s[:, 3], "benign answer precision": s[:, 6] / s[:, 5]}
    return {k: (round(float(np.nanpercentile(v, 2.5)), 5), round(float(np.nanpercentile(v, 97.5)), 5))
            for k, v in stats.items()}


def bootstrap_table(systems, y_test, flags):
    return pd.DataFrame({m: bootstrap(answers(s, "test", flags), y_test) for m, s in systems.items()}).T.rename_axis("95% CI")


# ------------------------------------------------------------------------------------------------ 5.1 covered flows
def covered_tables(systems, y_test, flags):
    """Per model and per class, on the covered flows (the known test flows that get a class)."""
    rows, per_cov = [], []
    for m, s in systems.items():
        d = answers(s, "test", flags)
        said = d < K
        yc, dc = y_test[said], d[said]
        ans = answered_classes(s)
        att_c, ben_c = yc != BENIGN, yc == BENIGN
        r = {"model": m, "flows covered": int(said.sum()), "coverage": said.mean(),
             "classes answered": ", ".join(CATEGORIES[c] for c in ans) or "none"}
        if said.any():
            r.update({"accuracy": accuracy_score(yc, dc), "wrong answers": int((yc != dc).sum()),
                      "attacks answered Benign": int((att_c & (dc == BENIGN)).sum()),
                      "attacks answered Benign, share of covered attacks": rate(dc == BENIGN, att_c),
                      "attacks in the Benign answers": rate(att_c, dc == BENIGN),
                      "Benign answered as an attack": int((ben_c & (dc != BENIGN)).sum()),
                      "macro precision (answered classes)": precision_score(yc, dc, labels=ans, average="macro",
                                                                            zero_division=np.nan),
                      "macro recall (answered classes)": recall_score(yc, dc, labels=ans, average="macro",
                                                                      zero_division=np.nan),
                      "macro F1 (answered classes)": f1_score(yc, dc, labels=ans, average="macro", zero_division=np.nan),
                      "weighted F1": f1_score(yc, dc, labels=range(K), average="weighted", zero_division=0)})
        rows.append(r)
        prec, rec, f1, support = precision_recall_fscore_support(yc, dc, labels=range(K), zero_division=np.nan)
        for c in range(K):
            per_cov.append({"model": m, "class": CATEGORIES[c], "answered": bool(np.isfinite(s["tau"][c])),
                            "precision": prec[c], "recall": rec[c], "F1": f1[c],
                            "covered flows of the class": int(support[c])})
    return pd.DataFrame(rows).set_index("model"), pd.DataFrame(per_cov).set_index(["model", "class"])


# ------------------------------------------------------------------------------------------------ 6. per class
def group_row(d, y_true, c):
    """Answer mix of rows whose true class is c (d: answer codes of these rows)."""
    wrong = d[(d != c) & (d < K)]
    return {"right class": (d == c).mean(), IDK: (d == K).mean(),
            "called Benign": (d == BENIGN).mean() if c != BENIGN else np.nan,
            "another class": ((d != c) & (d < K) & ((d != BENIGN) | (c == BENIGN))).mean(),
            "most common wrong class": CATEGORIES[np.bincount(wrong, minlength=K).argmax()] if len(wrong) else ""}


def per_class_tables(systems, y_test, labels_test, flags):
    """Per true class (with the average across attack classes), and per sub-label."""
    rows = []
    for m, s in systems.items():
        d = answers(s, "test", flags)
        for c in range(K):
            mine = y_test == c
            rows.append({"model": m, "class": CATEGORIES[c], "rows": int(mine.sum()), **group_row(d[mine], y_test, c),
                         "answer precision": rate(y_test == c, d == c)})
    per_class = pd.DataFrame(rows).set_index(["model", "class"])
    numeric = ["right class", IDK, "called Benign", "another class", "answer precision"]
    for m in MODELS:
        per_class.loc[(m, "average across attack classes"), numeric] = (
            per_class.loc[m].reindex(ATTACK_CATEGORIES)[numeric].mean())
    per_class = per_class.sort_index(level=0, sort_remaining=False)

    rows = []
    for m, s in systems.items():
        d = answers(s, "test", flags)
        for lab in sorted(set(labels_test)):
            mine = labels_test == lab
            c = int(y_test[mine][0])
            rows.append({"model": m, "Label": lab, "class": CATEGORIES[c], "rows": int(mine.sum()),
                         **group_row(d[mine], y_test, c)})
    return per_class, pd.DataFrame(rows).set_index(["model", "Label"])


# ------------------------------------------------------------------------------------------------ 7. held-out Spoofing
def held_out_tables(systems, y_test, y_spoof, flags):
    """What each model answers on Spoofing, the open-set view, and the answer mix."""
    y_open = np.r_[y_test, np.full(len(y_spoof), K)]  # Spoofing's right answer is code K
    print(f"open-set mix: {len(y_test):,} known test rows and {len(y_spoof):,} Spoofing rows")
    rows, spoof_mix = [], []
    for m, s in systems.items():
        d = answers(s, "spoofing", flags)
        p = s["p"]["spoofing"]
        counts = np.bincount(d, minlength=K + 1)
        spoof_mix.append({"model": m, **dict(zip(ANSWERS, counts / len(d)))})
        d_open = np.r_[answers(s, "test", flags), d]
        rows.append({"model": m, "rows": len(d), IDK: (d == K).mean(), "called Benign": (d == BENIGN).mean(),
                     "called an attack class": ((d < K) & (d != BENIGN)).mean(),
                     "most common class answer": CATEGORIES[counts[:K].argmax()] if counts[:K].sum() else "",
                     "forced answer: called Benign": (p.argmax(axis=1) == BENIGN).mean(),
                     "AUROC of 1 - top probability": auroc(1 - s["p"]["test"].max(axis=1), 1 - p.max(axis=1)),
                     "open-set accuracy": accuracy_score(y_open, d_open),
                     "open-set macro F1": f1_score(y_open, d_open, labels=range(K + 1), average="macro",
                                                   zero_division=0)})
    return pd.DataFrame(rows).set_index("model"), pd.DataFrame(spoof_mix).set_index("model")


def gate_spoofing_table(score, vote, flags):
    """Share of Spoofing and known test rows each detector and the vote flag, and each detector's AUROC."""
    rows = []
    for d in DETECTORS:
        lim = vote["limits"][d]
        rows.append({"flagged by": d, "Spoofing flagged": (score["spoofing"][d] > lim).mean(),
                     "known test flagged": (score["test"][d] > lim).mean(),
                     "AUROC, Spoofing vs known test": auroc(score["test"][d], score["spoofing"][d])})
    rows.append({"flagged by": f"majority vote ({VOTES_NEEDED} of 3)", "Spoofing flagged": flags["spoofing"].mean(),
                 "known test flagged": flags["test"].mean(), "AUROC, Spoofing vs known test": np.nan})
    return pd.DataFrame(rows).set_index("flagged by")


# ------------------------------------------------------------------------------------------------ 8. calibration
def calibration(p, y, bins=15):
    conf, right = p.max(axis=1), p.argmax(axis=1) == y
    which = np.minimum((conf * bins).astype(int), bins - 1)
    ece = sum(abs(conf[which == b].mean() - right[which == b].mean()) * (which == b).mean()
              for b in range(bins) if (which == b).any())
    return {"ECE (top label)": ece, "Brier": np.mean(((p - np.eye(K)[y]) ** 2).sum(axis=1)),
            "NLL": -np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0)))}


def calibration_table(systems, y_test, y_thr, flags):
    """Calibration with the raw, fitted and capped temperature. Also prints the share of test answers that change if
    the thresholds are retuned with the uncapped temperature."""
    ok_test, ok_thr = ~flags["test"], ~flags["thr"]
    rows, changed = [], {}
    for m, s in systems.items():
        for reading, T in [("raw, T = 1", 1.0), ("fitted", s["T fitted"]), ("capped (used)", s["T"])]:
            rows.append({"model": m, "temperature": reading, "T": T,
                         **calibration(softmax(s["z"]["test"] / T, axis=1), y_test)})
        p_fit = {p: softmax(s["z"][p] / s["T fitted"], axis=1) for p in ("thr", "test")}
        tau_fit = np.array([r["tau"] for r in tune_thresholds(p_fit["thr"][ok_thr], y_thr[ok_thr])])
        changed[m] = (decide(p_fit["test"], ~ok_test, tau_fit) != answers(s, "test", flags)).mean()
    print("share of test answers that change without the cap:", {k: round(float(v), 5) for k, v in changed.items()})
    return pd.DataFrame(rows).set_index(["model", "temperature"])


# ------------------------------------------------------------------------------------------------ 9. standard metrics
SETTINGS = ["1. all rows", "2. gate removed", '3. "I do not know" removed']
TIE_ORDER = [c for c in range(K) if c != BENIGN] + [BENIGN]  # a tie goes to the attack class listed first


def ceiling(keys, y):
    """Jerabek et al. Eq. 1 (maximum achievable accuracy) on these rows: each group of identical keys gets its majority class."""
    counts = pd.crosstab(keys, y).reindex(columns=TIE_ORDER, fill_value=0)
    best = pd.Series(np.array(TIE_ORDER)[counts.to_numpy().argmax(axis=1)], index=counts.index)
    pred = best.loc[keys].to_numpy()
    return accuracy_score(y, pred), f1_score(y, pred, labels=range(K), average="macro", zero_division=0)


def standard_metrics(y, p, pred, scored, test_keys):
    yo, po, pr = y[scored], p[scored], pred[scored]
    att, ben = yo != BENIGN, yo == BENIGN
    r = {"rows answered": scored.mean(), "accuracy": accuracy_score(yo, pr),
         "macro F1": f1_score(yo, pr, labels=range(K), average="macro", zero_division=0),
         "weighted F1": f1_score(yo, pr, labels=range(K), average="weighted", zero_division=0),
         "macro precision": precision_score(yo, pr, labels=range(K), average="macro", zero_division=0),
         "macro recall": recall_score(yo, pr, labels=range(K), average="macro", zero_division=0),
         "AUC-ROC (OvR, macro)": (roc_auc_score(yo, po, multi_class="ovr", average="macro", labels=range(K))
                                  if len(set(yo)) == K else np.nan),
         "attacks called benign": rate(pr == BENIGN, att), "benign called attack": rate(pr != BENIGN, ben)}
    for key_name, keys in test_keys.items():
        r[f"MaxAcc, {key_name}"], r[f"MaxF1, {key_name}"] = ceiling(keys[scored], yo) if scored.any() else (np.nan, np.nan)
    return r


def standard_tables(systems, test_frame, y_test, selected, features, flags):
    """The standard metrics in the three settings, and the confusion counts in long form. Returns (table, confusion
    rows, the name of the all-features key)."""
    all_key = f"all {len(features)} features"
    # Keys of the test rows: identical keys mean rows a model cannot tell apart
    test_keys = {"model inputs": pd.util.hash_pandas_object(test_frame[selected], index=False).to_numpy(),
                 all_key: test_frame["hash"].to_numpy()}
    flags_test = flags["test"]
    rows, confusion_rows = [], []
    for m, s in systems.items():
        p = s["p"]["test"]
        forced = p.argmax(axis=1)
        d = answers(s, "test", flags)
        for setting, pred, scored in [(SETTINGS[0], forced, np.ones(len(d), bool)), (SETTINGS[1], forced, ~flags_test),
                                      (SETTINGS[2], d, d < K)]:
            rows.append({"setting": setting, "model": m, **standard_metrics(y_test, p, pred, scored, test_keys)})
            shown = np.where(scored, pred, K)  # rows not scored count as "I do not know"
            cm = confusion_matrix(y_test, shown, labels=range(K + 1))[:K]
            confusion_rows += [{"setting": setting, "model": m, "true": CATEGORIES[a], "answer": ANSWERS[b],
                                "rows": int(cm[a, b])} for a in range(K) for b in range(K + 1)]
    standard = pd.DataFrame(rows).set_index(["setting", "model"]).sort_index(level="setting", sort_remaining=False)
    return standard, pd.DataFrame(confusion_rows), all_key
