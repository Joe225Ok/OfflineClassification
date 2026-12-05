"""The whole pipeline, section by section, in one process. Each step prints what it found and writes its tables to
the results folder and its figures to the figures folder (see config.py). Run it with src/run_all.py, which adds the
overwrite safeguard.
"""
import time

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from . import config as C
from . import data, features, metrics, plots
from .config import EVAL_PARTS, MODELS, SEED
from .gate import Detectors, gate_flags, part_scores, set_gate
from .models import answers, build_system, fit_models, infer


def show(title, value):
    """Print a section title and a table."""
    print(f"\n--- {title}")
    print(value.to_string() if hasattr(value, "to_string") else value)


def run():
    C.make_dirs()
    out, fig_dir = C.OUT, C.FIG_DIR

    print("\n=== 1. Data")
    raw, summary = data.load_or_build()
    show("rows per category", summary)
    show("the time split per sub-label", data.time_split_check(raw))
    del raw
    frames, feature_names, parts = data.load_frames()
    show("parts and class shares", parts)

    print("\n=== 2. Feature selection")
    selected, _, selection = features.select_features(frames, feature_names)
    show("feature selection", selection.round(4))

    print("\n=== 3. The OOD gate")
    scaler = StandardScaler().fit(frames["train"][selected])
    X = {p: scaler.transform(f[selected]) for p, f in frames.items()}
    Y = {p: f["y"].to_numpy() for p, f in frames.items()}  # class index; -1 for Spoofing
    det = Detectors(X["train"], Y["train"], selected)
    score = part_scores(det, X, selected)
    vote, gate_table = set_gate(score)
    gate_table.to_csv(out / "gate.csv")
    show("gate", gate_table.round(4))
    flags = {p: gate_flags(score[p], vote) for p in EVAL_PARTS}

    print("\n=== 4. Models, temperature and thresholds")
    logits_fn, mlp = fit_models(X["train"], Y["train"], X["thr"], selected)
    print(f"{len(selected)} inputs; MLP trained for {mlp.n_iter_} epochs")
    t0 = time.time()
    systems = {m: build_system(m, logits_fn, X, Y, flags) for m in MODELS}
    print(f"systems built in {time.time() - t0:.0f}s")
    # The deployment path gives the same answers as the measurements, on a sample of test rows
    check = np.sort(np.random.default_rng(SEED).choice(len(frames["test"]), min(3_000, len(frames["test"])),
                                                       replace=False))
    for m, s in systems.items():
        assert (infer(s, frames["test"].iloc[check], scaler, selected, logits_fn, det, vote)
                == answers(s, "test", flags)[check]).all(), m
    thresholds = pd.DataFrame([{"model": m, "T fitted": s["T fitted"], "T": s["T"], **r}
                               for m, s in systems.items() for r in s["thresholds"]]).set_index(["model", "class"])
    thresholds.to_csv(out / "thresholds.csv")
    print("for a class whose target is not met, 'answered' and 'precision' show its best observed precision at any cut-off")
    show("thresholds", thresholds.round(4))

    y_test = Y["test"]
    print("\n=== 5. Known traffic")
    known = metrics.known_traffic(systems, y_test, flags)
    known.to_csv(out / "known_traffic.csv")
    show("known traffic", known.round(4))
    cis = metrics.bootstrap_table(systems, y_test, flags)
    cis.to_csv(out / "bootstrap.csv")
    show("bootstrap 95% intervals", cis)

    print("\n=== 5.1 Covered flows only")
    covered, per_class_covered = metrics.covered_tables(systems, y_test, flags)
    covered.to_csv(out / "covered_metrics.csv")
    per_class_covered.to_csv(out / "covered_per_class.csv")
    show("covered flows", covered.round(4).T)
    show("covered flows per class", per_class_covered.round(4))

    print("\n=== 6. Per class")
    per_class, per_label = metrics.per_class_tables(systems, y_test, frames["test"]["Label"].to_numpy(), flags)
    per_class.to_csv(out / "per_class.csv")
    per_label.to_csv(out / "per_label.csv")
    show("per class", per_class.round(4))

    print("\n=== 7. Held-out Spoofing")
    held_table, spoof_mix = metrics.held_out_tables(systems, y_test, Y["spoofing"], flags)
    held_table.to_csv(out / "held_out_spoofing.csv")
    spoof_mix.to_csv(out / "spoofing_answers.csv")
    show("held-out Spoofing", held_table.round(4))
    gate_held = metrics.gate_spoofing_table(score, vote, flags)
    gate_held.to_csv(out / "gate_spoofing.csv")
    plots.plot_gate_roc(score, gate_held, fig_dir / "gates_spoofing.png")
    show("the gate on Spoofing", gate_held.round(4))

    print("\n=== 8. Calibration on test")
    calib = metrics.calibration_table(systems, y_test, Y["thr"], flags)
    calib.to_csv(out / "calibration.csv")
    show("calibration", calib.round(4))

    print("\n=== 9. Standard metrics in three settings")
    standard, confusion, all_key = metrics.standard_tables(systems, frames["test"], y_test, selected, feature_names, flags)
    standard.to_csv(out / "standard_metrics.csv")
    confusion.to_csv(out / "confusion.csv", index=False)
    show("standard metrics", standard[["rows answered", "accuracy", "MaxAcc, model inputs", "macro F1",
                                       "MaxF1, model inputs", "weighted F1", "AUC-ROC (OvR, macro)",
                                       "attacks called benign", "benign called attack", f"MaxAcc, {all_key}"]].round(4))
    plots.plot_confusions(systems, y_test, len(Y["spoofing"]), flags, fig_dir)
    print("\nfigures written to", fig_dir)
