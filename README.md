# OfflineClassification

An offline, second-line classifier for IoT network traffic. It reviews captured flows and gives each flow one of
K known classes (Benign and the known attack categories) or **"I do not know"** when it is not sure. The K+1 idea
(K known classes plus one "unknown" answer) follows Talpini et al. (2024): J. Talpini, F. Sartori and M. Savi,
"Enhancing trustworthiness in ML-based network intrusion detection with uncertainty quantification," Journal of
Reliable Intelligent Environments, vol. 10, no. 4, pp. 501-520, 2024.

Data: CIC IoT-DIAD 2024, flow-based features (CICFlowMeter), from the Canadian Institute for Cybersecurity:
https://www.unb.ca/cic/datasets/iot-diad-2024.html. The data is not in this repository. Download it from that page
and put it in `data/raw/` (see "Reproducing the results"). You can raise an issue in this repository to
receive the fitted models.

## Layout

| Folder | Contents |
|---|---|
| `data/raw/` | The dataset, as downloaded from the dataset page above: `Flow_Based_CIC-IoT-IDAD-Dataset-2024/` (one folder per category). Not in the repository |
| `data/cache/`, `data/models/`, `data/results/`, `data/figures/` | Files built by the pipeline: cached tables, fitted models, result tables and figures. Only `data/results/` and `data/figures/` are in the repository |
| `notebooks/` | `k_plus_1.ipynb`, the whole pipeline in one notebook |
| `src/k_plus_1/` | The notebook's pipeline as Python modules: `config`, `data`, `features`, `gate`, `models`, `metrics`, `plots`, `pipeline`, `safeguard`, `cache`, and `deploy` (inference) |
| `src/run_all.py` | Runs the whole pipeline end to end (see below) |
| `src/audit_data.py` | Recomputes the data audit (section 0 of the notebook) from the raw files: `data/results/data_audit.json` |
| `src/export_model.py` | Collects the fitted system into one bundle for inference |
| `src/infer.py` | Answers new flow files with the fitted system, without fitting anything |
| `tests/` | Automated tests: `unit/`, `integration/` and `regression/` (see "Tests" below) |
| `requirements.txt` | The exact package versions used |
| `pyproject.toml` | Test and coverage settings |
| `.github/workflows/sonarcloud.yml`, `sonar-project.properties` | Runs the tests and the SonarCloud analysis on GitHub |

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
5. Run `python src/audit_data.py`. It recomputes the audit numbers of section 0 (about 3 minutes).
6. Run `git status data/`. Files listed as modified differ from the committed results.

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
- `--out` must be inside the folder you run the command from, after `..` and links are resolved. Otherwise the
  command stops and writes nothing. This way a command written by someone else, such as an AI agent, cannot
  overwrite files elsewhere. To write somewhere else, run the command from that folder.

`src/export_model.py` uses the saved feature selection and the four saved models, and stops if any is missing. It
checks that the bundle gives the same thresholds as `data/results/thresholds.csv` and the same answers as the pipeline
on every test flow.

**The fitted models are not in the repository.** They are too large for it (the random forest alone is about 850 MB),
so inference needs a local run of `src/run_all.py` and `src/export_model.py` first. If you need the fitted models,
please raise an issue.

## Tests

The tests need no download: they use small synthetic data and the committed tables in `data/results/`. They never
write to `data/`: every test works in a temporary folder.

| Folder | What it checks |
|---|---|
| `tests/unit/` | Single functions, against values worked out by hand: the 95% precision bound (299 right answers is the smallest number that reaches 99%), the thresholds, the answer rule, the gate vote, the cleaning, the time split, the metrics and safe file writing |
| `tests/integration/` | Parts working together: the fitted gate detectors, a whole run through the overwrite safeguard, sections 3 to 9 of the pipeline on synthetic data, and an end-to-end run of `src/run_all.py`, `src/export_model.py` and `src/infer.py` on a tiny synthetic dataset with the folder layout, file names and columns of the raw data |
| `tests/regression/` | The committed tables in `data/results/` still follow the code's rules (for example, every lower bound in `thresholds.csv` matches the precision bound, and the gate keeps its 5% budget) |

The synthetic raw data only shows that the code runs end to end and that its parts agree. It says nothing about the real
results.

### Running the tests

From the repo root, after `pip install -r requirements.txt pytest pytest-cov`:

```
pytest                                   # all tests, about 1 minute
pytest tests/unit                        # one folder only
pytest --cov                             # with a coverage summary in the terminal
pytest --cov --cov-report=html           # coverage per line, in htmlcov/index.html
```

Use `pytest --cov` without a folder. The settings in `pyproject.toml` then count every file in `src/`, also a file
that no test imports (it shows as 0%). `pytest --cov=.` replaces these settings and can leave such files out of the
report, which makes the coverage look higher than it is. Coverage reports (`.coverage`, `coverage.xml`, `htmlcov/`, `test-results.xml`) are not kept in
the repository.

### On every push

The GitHub workflow `.github/workflows/sonarcloud.yml` runs on every push to `main` and on every pull request:

1. It installs Python 3.13.7 and the packages in `requirements.txt` on Ubuntu 24.04.
2. It runs all tests with coverage (`coverage.xml`) and a test report (`test-results.xml`).
3. It sends both to SonarCloud with the code analysis, even when a test fails, so the failures show there.

The results are on the Actions tab of the GitHub repository and on SonarCloud. The workflow needs the repository
secret `SONAR_TOKEN` (GitHub: Settings, Secrets and variables, Actions).

`Artificial Intelligence (AI) Disclosure`
During the preparation of this work, the author used Claude Opus 5.5 (Anthropic) to generate initial boilerplate code. The research methodology and design were developed by the author. All AI-generated code was reviewed, revised, and validated by the author, who takes full responsibility for the final code and the content of this work.
