# OfflineClassification

An offline, second-line classifier for IoT network traffic. It reviews captured flows and gives each flow one of
K known classes (Benign and the known attack categories) or **"I do not know"** when it is not sure. The K+1 idea
(K known classes plus one "unknown" answer) follows Talpini et al. (2024): J. Talpini, F. Sartori and M. Savi,
"Enhancing trustworthiness in ML-based network intrusion detection with uncertainty quantification," Journal of
Reliable Intelligent Environments, vol. 10, no. 4, pp. 501-520, 2024.

Data: CIC IoT-DIAD 2024, flow-based features (CICFlowMeter), from the Canadian Institute for Cybersecurity:
https://www.unb.ca/cic/datasets/iot-diad-2024.html. The data is not in this repository. Download it from that page
and put it in `data/raw/` (see "Reproducing the results").

## Layout

| Folder | Contents |
|---|---|
| `data/raw/` | The dataset, as downloaded from the dataset page above: `Flow_Based_CIC-IoT-IDAD-Dataset-2024/` (one folder per category). Not in the repository |
| `data/cache/`, `data/models/`, `data/results/`, `data/figures/` | Files built by the pipeline: cached tables, fitted models, result tables and figures. Only `data/results/` and `data/figures/` are in the repository |
| `notebooks/` | `k_plus_1.ipynb`, the whole pipeline in one notebook |
| `src/k_plus_1/` | The notebook's pipeline as Python modules: `config`, `data`, `features`, `gate`, `models`, `metrics`, `plots`, `pipeline`, `safeguard`, `cache`, and `deploy` (inference) |
| `src/run_all.py` | Runs the whole pipeline end to end (see below) |
| `src/export_model.py` | Collects the fitted system into one bundle for inference |
| `src/infer.py` | Answers new flow files with the fitted system, without fitting anything |
| `requirements.txt` | The exact package versions used |

Data is kept outside `src/`. Nothing under `data/` is edited by hand.

## Reproducing the results

The result tables in `data/results/` and the figures in `data/figures/` are in the repository. To rebuild them from
the raw data and check that they match:

1. Use Python 3.13.7 and install the exact package versions: `pip install -r requirements.txt`.
2. Download the flow-based features of CIC IoT-DIAD 2024 from https://www.unb.ca/cic/datasets/iot-diad-2024.html
   and put them, unchanged, in `data/raw/Flow_Based_CIC-IoT-IDAD-Dataset-2024/` (one folder per category, as in the
   download). The raw data, the cached tables and the fitted models are not in the repository.
3. Delete `data/results/selected_features.json`, so that the feature selection is computed again as well.
4. From the repo root, run `python src/run_all.py --yes`.
5. Run `git status data/`. Files listed as modified differ from the committed results.

Every random step uses the seed 0. A rebuild from the raw data on the machine that produced the results gave
byte-identical tables and figures, except two random forest AUROC values that differed after the 9th decimal. Other
hardware, thread counts or package versions may give small differences of this kind.

The notebook `notebooks/k_plus_1.ipynb` runs the same pipeline in one file and writes to the same folders.

## Running the pipeline as scripts

From the repo root:

```
python src/run_all.py           # asks before it replaces existing results or figures
python src/run_all.py --yes     # replaces them without asking (a backup is still kept)
```

A smoke test on small samples, with every output in its own folder: set `QUICK=<folder>` in the environment, then
run `python src/run_all.py --yes`.

How the results are protected:

1. Before the run, the existing files in `data/results/` and `data/figures/` that the run will replace are listed,
   and you are asked yes or no. `--yes` skips the question.
2. The run writes into a staging folder (`data/.staging/`), not into `data/results/` or `data/figures/`.
3. Only if the run succeeds are the old files copied to `data/backup/<time>/` and replaced by the new ones. If the
   replacing fails half way, the old files are put back.
4. If the run fails, nothing in `data/results/` or `data/figures/` changes.

Cached data (`data/cache/`) and fitted models (`data/models/`) are reused and are only written when they are
missing. They are written to a temporary file first, so a failed run never leaves a broken cache.

## Inference on new flows

`src/infer.py` gives each flow in new CICFlowMeter CSV files one of the 6 known classes or "I do not know". It only
loads fitted parts: it never selects features or fits a model. Inference exists only in these scripts: the notebook
has no inference mode.

```
python src/export_model.py                                    # once, after run_all.py: builds the bundle
python src/infer.py --model XGBoost --out answers.csv flows.csv more_flows/
```

- `--model` is one of `MLP`, `XGBoost`, `logistic regression`, `random forest`.
- The input needs the CIC IoT-DIAD 2024 columns. The rows are cleaned with the training rules. A flow with a negative,
  missing or infinite value gets "I do not know".
- The output has one row per flow: file, row number, identifiers (when present), answer, reason, top class and its
  probability, and whether the gate flagged it.
- If `--out` exists, you are asked before it is replaced (`--yes` skips the question). The old file is kept as
  `<name>.bak-<time>`.

`src/export_model.py` uses the saved feature selection and the four saved models, and stops if any is missing. It
checks that the bundle gives the same thresholds as `data/results/thresholds.csv` and the same answers as the pipeline
on every test flow.

**The fitted models are not in the repository.** They are too large for it (the random forest alone is about 850 MB),
so inference needs a local run of `src/run_all.py` and `src/export_model.py` first. If you need the fitted models,
please raise an issue.
