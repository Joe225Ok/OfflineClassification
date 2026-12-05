"""Settings shared by every module: paths, the classes, the design constants and the smoke-test switch.

The only input is data/raw/Flow_Based_CIC-IoT-IDAD-Dataset-2024/. Every random step uses SEED = 0. Built data goes to
data/cache/, fitted models to data/models/, the feature selection and tables to data/results/ and figures to
data/figures/. Delete them to recompute.

QUICK=<folder> in the environment runs a smoke test: the first 2,000 rows of each file, small samples and short
training, with every output written to that folder.
"""
import os
import warnings
from pathlib import Path

SEED = 0
ROOT = Path(__file__).resolve().parents[2]  # the repo root (src/k_plus_1/config.py -> repo)
RAW_DIR = ROOT / "data" / "raw" / "Flow_Based_CIC-IoT-IDAD-Dataset-2024"
DATA_OUT = ROOT / "data" / "cache"     # the built data
OUT = ROOT / "data" / "results"        # feature selection and tables
MODEL_DIR = ROOT / "data" / "models"   # fitted models, reused on rerun
FIG_DIR = ROOT / "data" / "figures"
QUICK = os.environ.get("QUICK")  # smoke test: first rows of each file, small samples, short training, all written to $QUICK
if QUICK:
    DATA_OUT = OUT = MODEL_DIR = FIG_DIR = Path(QUICK)
    warnings.filterwarnings("ignore")  # short training does not converge


def make_dirs():
    """Create the output folders."""
    for d in (DATA_OUT, OUT, MODEL_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)


def output_dirs():
    """The four output folders by role (in a smoke test they are all the same folder)."""
    return {"cache": DATA_OUT, "results": OUT, "models": MODEL_DIR, "figures": FIG_DIR}


def redirect(mapping):
    """Point output folders somewhere else for this process. mapping: {current folder: new folder}. Used by the
    safeguard to make a run write its results and figures into a staging folder first."""
    global DATA_OUT, OUT, MODEL_DIR, FIG_DIR, PARQUET
    DATA_OUT, OUT, MODEL_DIR, FIG_DIR = (mapping.get(d, d) for d in (DATA_OUT, OUT, MODEL_DIR, FIG_DIR))
    PARQUET = {name: DATA_OUT / f"{name}.parquet" for name in PARQUET}


# ------------------------------------------------------------------------------------------------- classes and answers
CATEGORIES = ["Benign", "DDoS", "DoS", "Recon", "Web-based", "Brute force"]  # the K known classes
K = len(CATEGORIES)
BENIGN = CATEGORIES.index("Benign")
ATTACK_CATEGORIES = [c for c in CATEGORIES if c != "Benign"]
IDK = "I do not know"
ANSWERS = CATEGORIES + [IDK]               # answer code K means "I do not know"
CLASS_INDEX = {c: i for i, c in enumerate(CATEGORIES)}
NON_FEATURES = ["Label", "category", "attack", "hash", "file", "pos", "ts", "split", "y"]

# ------------------------------------------------------------------------------------------------------------ the data
FOLDER_TO_CATEGORY = {"Benign": "Benign", "BruteForce": "Brute force", "DDoS": "DDoS", "DoS": "DoS",
                      "Recon": "Recon", "Spoofing": "Spoofing", "Web-Based": "Web-based"}
CAPS = {"Benign": 450_000, "DDoS": 200_000, "DoS": 125_000, "Recon": 100_000, "Web-based": None,
        "Brute force": None, "Spoofing": 50_000}
# Sub-labels whose files hold no flow of the protocol they are named after (see the data audit): not used
DROPPED_LABELS = {"DDoS-ICMP_Flood": "no ICMP flow in the files", "DDoS-ICMP_Fragmentation": "no ICMP flow in the files",
                  "Mirai-greeth_flood": "no GRE flow in the files"}
IDENTIFIERS = ["Flow ID", "Src IP", "Src Port", "Dst IP", "Dst Port", "Timestamp", "Label"]
PROTOCOLS = {"TCP": 6, "UDP": 17, "ICMP": 1}
TS_FORMAT = "%d/%m/%Y %I:%M:%S %p"  # e.g. 22/07/2022 04:00:53 PM
QUICK_ROWS = 2_000
SPLIT_SHARES = {"train": 0.6, "val": 0.2, "test": 0.2}
PARQUET = {name: DATA_OUT / f"{name}.parquet" for name in ["raw", "train", "val", "test", "spoofing"]}
QUICK_SIZES = [("train", 40_000), ("val", 16_000), ("test", 16_000), ("spoofing", 3_000)]  # rows kept in a smoke test

# ------------------------------------------------------------------------------------------- gate, models, thresholds
MLP_HIDDEN = (256, 128)
TARGET_PRECISION = 0.99                    # the 95% lower bound on the precision of the answer "c" must reach this
DETECTORS = ["Mahalanobis", "Isolation Forest", "k-NN distance"]  # the gate's voters, all on the scaled inputs
VOTES_NEEDED = 2                           # the gate flags a row if at least this many detectors flag it
OOD_BUDGET, OOD_Q_MIN = 0.05, 0.90         # the gate flags at most 5% of known validation rows; lowest quantile a limit may sit at
NEIGHBOURS = 15                            # k of the k-NN distance detector
DEPLOY_RATE = 0.01                         # attack share assumed for the "real network" precision
PROB_EPS = 1e-6                            # random forest probabilities are clipped to [eps, 1] before the log
MODELS = ["MLP", "XGBoost", "logistic regression", "random forest"]  # k-NN is used only in the gate
EVAL_PARTS = ["cal", "thr", "test", "spoofing"]
