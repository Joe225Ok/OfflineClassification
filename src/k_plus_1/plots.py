"""Figures: the gate's ROC on held-out Spoofing (section 7) and the confusion matrices (section 9).

Figure 1: forced answer (top class). Figure 2: the K+1 answer actually given, with a row for Spoofing. Figure 3: the
covered flows only. A cell's percentage is its share of the rows of the true class.
"""
import matplotlib

matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import confusion_matrix, roc_curve  # noqa: E402

from .config import ANSWERS, CATEGORIES, DETECTORS, IDK, K, MODELS  # noqa: E402
from .models import answers  # noqa: E402

# Reference palette
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#2e9e6b"
INK, INK_2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlecolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2, "lines.markersize": 7, "legend.frameon": False, "font.size": 10,
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"],
})

SHORT = {"Benign": "Benign", "DDoS": "DDoS", "DoS": "DoS", "Recon": "Recon", "Web-based": "Web",
         "Brute force": "Brute", IDK: "IDK", "Spoofing": "Spoofing\n(new)"}


def plot_gate_roc(score, gate_held, path):
    """Each detector's ROC (Spoofing against known test rows), with a dot where its limit sits."""
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--", zorder=1)
    for d, color in zip(DETECTORS, [BLUE, ORANGE, GREEN]):
        known_s, held = score["test"][d], score["spoofing"][d]
        fpr, tpr, _ = roc_curve(np.r_[np.zeros(len(known_s)), np.ones(len(held))], np.r_[known_s, held])
        ax.plot(fpr, tpr, color=color, zorder=3, label=f"{d}, AUROC {gate_held.loc[d, 'AUROC, Spoofing vs known test']:.3f}")
        ax.plot(gate_held.loc[d, "known test flagged"], gate_held.loc[d, "Spoofing flagged"], "o", color=color, zorder=4)
    vote_row = gate_held.iloc[-1]
    ax.plot(vote_row["known test flagged"], vote_row["Spoofing flagged"], "s", color=INK, zorder=5, label="majority vote")
    ax.set_title("Gate on held-out Spoofing", loc="left", fontsize=11)
    ax.set_xlabel("Known test rows flagged")
    ax.set_ylabel("Spoofing rows flagged")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_matrices(mats, row_names, col_names, title, path):
    fig, axes = plt.subplots(1, len(MODELS), figsize=(3.0 * len(MODELS), 0.42 * len(row_names) + 1.5), squeeze=False)
    for ax, m in zip(axes[0], MODELS):
        cm = mats[m].astype(float)
        share = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for a in range(cm.shape[0]):
            for b in range(cm.shape[1]):
                if cm[a, b]:
                    ax.text(b, a, f"{share[a, b]:.0%}" if share[a, b] >= 0.005 else "<1%", ha="center", va="center",
                            fontsize=9.5, color="white" if share[a, b] > 0.5 else INK)
        ax.set_xticks(range(len(col_names)), [SHORT[c] for c in col_names], fontsize=10, rotation=90)
        ax.set_yticks(range(len(row_names)), [SHORT[c] for c in row_names], fontsize=10)
        ax.grid(False)
        ax.set_title(m, loc="left", fontsize=12)
    axes[0][0].set_ylabel("true class", fontsize=11)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusions(systems, y_test, n_spoof, flags, fig_dir):
    """Figures 1, 2 and 3."""
    forced_mats = {m: confusion_matrix(y_test, s["p"]["test"].argmax(axis=1), labels=range(K)) for m, s in systems.items()}
    plot_matrices(forced_mats, CATEGORIES, CATEGORIES,
                  f"Forced answer (top class), known test rows ({len(y_test):,}). % of all rows of the true class",
                  fig_dir / "confusion_forced.png")

    kplus1_mats = {}
    for m, s in systems.items():
        known_cm = confusion_matrix(y_test, answers(s, "test", flags), labels=range(K + 1))[:K]
        spoof_row = np.bincount(answers(s, "spoofing", flags), minlength=K + 1)[None, :]
        kplus1_mats[m] = np.vstack([known_cm, spoof_row])
    plot_matrices(kplus1_mats, CATEGORIES + ["Spoofing"], ANSWERS,
                  f"K+1 answer (gate and per-class thresholds): known test rows and held-out Spoofing "
                  f"({n_spoof:,}). IDK = I do not know. % of all rows of the true class",
                  fig_dir / "confusion_k_plus_1.png")

    covered_mats = {}
    for m, s in systems.items():
        d = answers(s, "test", flags)
        covered_mats[m] = confusion_matrix(y_test[d < K], d[d < K], labels=range(K))
    plot_matrices(covered_mats, CATEGORIES, CATEGORIES,
                  "Covered flows only (pass the gate and the threshold): true class by answer. "
                  "% of the covered flows of the true class",
                  fig_dir / "confusion_covered.png")
