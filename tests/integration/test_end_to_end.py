"""The whole pipeline on a tiny synthetic dataset with the layout of the raw data: src/run_all.py (data, feature
selection, gate, models, every table and figure), then src/export_model.py (the deploy bundle) and src/infer.py
(answers for new flows).

The synthetic raw files have the folder layout, file names and columns of CIC IoT-DIAD 2024 (flow-based features), but
only about 150 made-up rows per sub-label. They test that the code runs end to end and that its parts agree with each
other. They say nothing about the real results. Everything is written to a temporary folder: the real data/ folder is
not touched.
"""
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from k_plus_1 import config as C
from k_plus_1 import data, safeguard

SRC = Path(__file__).resolve().parents[2] / "src"
ROWS_PER_FILE = 150
# folder -> [(file name, class number used to place the rows)]
FILES = {
    "Benign": [("BenignTraffic1.pcap_Flow.csv", 0), ("BenignTraffic2.pcap_Flow.csv", 0)],
    "DDoS": [("DDoS-SYN_Flood1.pcap_Flow.csv", 1)],
    "DoS": [("DoS-UDP_Flood1.pcap_Flow.csv", 2)],
    "Recon": [("Recon-PortScan1.pcap_Flow.csv", 3)],
    "Web-Based": [("SqlInjection1.pcap_Flow.csv", 4)],
    "BruteForce": [("DictionaryBruteForce1.pcap_Flow.csv", 5)],
    "Spoofing": [("DNS_Spoofing1.pcap_Flow.csv", 40)],  # far away from every known class
}
DROPPED_FILES = [("DDoS", "DDoS-ICMP_Flood1.pcap_Flow.csv"), ("DDoS", "DDoS-ICMP_Fragmentation1.pcap_Flow.csv"),
                 ("DDoS", "Mirai-greeth_flood1.pcap_Flow.csv")]
EXPECTED_TABLES = ["gate.csv", "thresholds.csv", "known_traffic.csv", "bootstrap.csv", "covered_metrics.csv",
                   "covered_per_class.csv", "per_class.csv", "per_label.csv", "held_out_spoofing.csv",
                   "spoofing_answers.csv", "gate_spoofing.csv", "calibration.csv", "standard_metrics.csv",
                   "confusion.csv", "cleaning_dropped.csv", "sampling_plan.csv", "feature_selection.csv",
                   "selected_features.json"]
EXPECTED_FIGURES = ["gates_spoofing.png", "confusion_forced.png", "confusion_k_plus_1.png", "confusion_covered.png"]


def synthetic_flows(rng, place, n, start, label):
    """n CICFlowMeter-like rows around `place`. The first row has a negative value (dropped by the cleaning), the
    second a zero duration with undefined rates (set to 0 by the cleaning), and one feature is constant and one a copy
    of another (both dropped by the feature rules)."""
    fwd = np.abs(rng.normal(10 * place + 5, 1.0, n))
    df = pd.DataFrame({
        "Flow ID": [f"10.0.0.{place}-{i}" for i in range(n)], "Src IP": "10.0.0.1", "Src Port": 1000 + np.arange(n),
        "Dst IP": "10.0.0.2", "Dst Port": 80,
        "Timestamp": [(start + pd.Timedelta(seconds=i)).strftime(C.TS_FORMAT) for i in range(n)],
        "Protocol": rng.choice([6, 17, 1], n),
        "Flow Duration": np.abs(rng.normal(1000 * (place + 1), 50, n)),
        "Flow Bytes/s": np.abs(rng.normal(100 * (place + 1), 5, n)),
        "Flow Packets/s": np.abs(rng.normal(place + 2, 0.3, n)),
        "Tot Fwd Pkts": fwd, "Tot Bwd Pkts": np.abs(rng.normal(3 * place + 2, 1.0, n)),
        "Fwd Pkt Len Mean": np.abs(rng.normal(40 + place, 2.0, n)),
        "Fwd Pkts Copy": 2 * fwd, "Unused Flag": 0.0, "Label": label})
    df.loc[0, "Tot Bwd Pkts"] = -1.0
    df.loc[1, "Flow Duration"] = 0.0
    df.loc[1, ["Flow Bytes/s", "Flow Packets/s"]] = [np.nan, np.inf]  # undefined rates, as in the real files
    return df


def write_raw(raw_dir):
    rng = np.random.default_rng(0)
    start = pd.Timestamp("2024-03-01 09:00:00")
    for folder, files in FILES.items():
        for k, (name, place) in enumerate(files):
            (raw_dir / folder).mkdir(parents=True, exist_ok=True)
            label = data.label_of(Path(name))
            synthetic_flows(rng, place, ROWS_PER_FILE, start + pd.Timedelta(hours=k), label).to_csv(
                raw_dir / folder / name, index=False)
    for folder, name in DROPPED_FILES:
        synthetic_flows(rng, 9, 5, start, data.label_of(Path(name))).to_csv(raw_dir / folder / name, index=False)
    # a file without a header row, as some files of the real dataset: skipped
    (raw_dir / "Recon" / "Recon-PingSweep1.pcap_Flow.csv").write_text("1,2,3\n4,5,6\n")


@pytest.fixture(scope="module")
def e2e(tmp_path_factory):
    root = tmp_path_factory.mktemp("repo")
    raw = root / "data" / "raw" / "Flow_Based_CIC-IoT-IDAD-Dataset-2024"
    write_raw(raw)
    dirs = {"DATA_OUT": root / "data" / "cache", "OUT": root / "data" / "results",
            "MODEL_DIR": root / "data" / "models", "FIG_DIR": root / "data" / "figures"}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(C, "ROOT", root)  # staging and backup folders go under the temporary root
        mp.setattr(C, "RAW_DIR", raw)
        mp.setattr(data, "RAW_DIR", raw)
        for name, folder in dirs.items():
            mp.setattr(C, name, folder)
        mp.setattr(C, "PARQUET", {n: dirs["DATA_OUT"] / f"{n}.parquet" for n in C.PARQUET})
        mp.setattr(data, "QUICK", None)

        # 0. the data audit, as `python src/audit_data.py`
        runpy.run_path(str(SRC / "audit_data.py"), run_name="__main__")
        audit = json.loads((dirs["OUT"] / "data_audit.json").read_text(encoding="utf-8"))

        # 1. the whole pipeline, as `python src/run_all.py --yes`
        mp.setattr(sys, "argv", ["run_all.py", "--yes"])
        with pytest.raises(SystemExit) as run_exit:
            runpy.run_path(str(SRC / "run_all.py"), run_name="__main__")
        first_thresholds = (dirs["OUT"] / "thresholds.csv").read_text()

        # 2. a second run reuses the cached data, selection and models, and replaces the results with a backup
        with pytest.raises(SystemExit) as rerun_exit:
            runpy.run_path(str(SRC / "run_all.py"), run_name="__main__")

        # 3. the deploy bundle, as `python src/export_model.py`
        runpy.run_path(str(SRC / "export_model.py"), run_name="__main__")

        # 4. answers for new flows, as `python src/infer.py --model XGBoost --out answers.csv --yes <files>`
        new = root / "new_flows"
        new.mkdir()
        day = pd.Timestamp("2024-04-01")
        flows = pd.concat([synthetic_flows(np.random.default_rng(1), 2, 20, day, "DoS-UDP_Flood"),
                           synthetic_flows(np.random.default_rng(2), 40, 20, day, "DNS_Spoofing")],
                          ignore_index=True)
        flows.to_csv(new / "flows.csv", index=False)
        out = root / "answers" / "answers.csv"
        mp.chdir(root)  # --out must be inside the folder infer.py is run from
        mp.setattr(sys, "argv", ["infer.py", "--model", "XGBoost", "--out", str(out), "--yes", str(new)])
        runpy.run_path(str(SRC / "infer.py"), run_name="__main__")
        first_answers = pd.read_csv(out)

        # 5. again without --yes: the user is asked (the answer is given here) and the old file is kept as a backup
        mp.setattr("builtins.input", lambda prompt="": "y")
        mp.setattr(sys, "argv", ["infer.py", "--model", "MLP", "--out", str(out), str(new / "flows.csv")])
        runpy.run_path(str(SRC / "infer.py"), run_name="__main__")

        yield {"audit": audit, "root": root, "dirs": dirs, "run_exit": run_exit.value.code, "rerun_exit": rerun_exit.value.code,
               "first_thresholds": first_thresholds, "first_answers": first_answers, "out": out, "flows": flows}


def test_pipeline_runs_and_writes_every_output(e2e):
    assert e2e["run_exit"] == 0 and e2e["rerun_exit"] == 0
    for name in EXPECTED_TABLES:
        assert (e2e["dirs"]["OUT"] / name).exists(), name
    for name in EXPECTED_FIGURES:
        assert (e2e["dirs"]["FIG_DIR"] / name).exists(), name
    assert not (e2e["root"] / "data" / ".staging").exists()  # the staging folder is removed


def test_cleaning_and_sampling(e2e):
    dropped = pd.read_csv(e2e["dirs"]["OUT"] / "cleaning_dropped.csv", index_col=0).iloc[:, 0]
    assert (dropped == 1 * pd.Series({"BenignTraffic": 2}).reindex(dropped.index, fill_value=1)).all()
    plan = pd.read_csv(e2e["dirs"]["OUT"] / "sampling_plan.csv")
    # the skipped and dropped files are not sampled
    assert not set(plan["label"]) & {"Recon-PingSweep", "DDoS-ICMP_Flood", "DDoS-ICMP_Fragmentation",
                                     "Mirai-greeth_flood"}
    # every kept row is sampled: the caps are far above these sizes
    assert (plan["sampled"] == plan["available"]).all()
    assert plan.set_index("label").loc["BenignTraffic", "sampled"] == 2 * (ROWS_PER_FILE - 1)


def test_feature_rules(e2e):
    sel = json.loads((e2e["dirs"]["OUT"] / "selected_features.json").read_text())
    assert sel["dropped by rule"]["Unused Flag"] == "constant in training"
    assert sel["dropped by rule"]["Fwd Pkts Copy"].startswith("|Spearman| 1.0000 with Tot Fwd Pkts")
    assert sel["selected"] and not {"Unused Flag", "Fwd Pkts Copy"} & set(sel["selected"])


def test_rerun_gives_the_same_results_and_keeps_a_backup(e2e):
    assert (e2e["dirs"]["OUT"] / "thresholds.csv").read_text() == e2e["first_thresholds"]
    backups = list((e2e["root"] / "data" / "backup").glob("*/*/thresholds.csv"))
    assert len(backups) == 1 and backups[0].read_text() == e2e["first_thresholds"]


def test_bundle_and_answers(e2e):
    assert len(list(e2e["dirs"]["MODEL_DIR"].glob("deploy_k6_fe_*.joblib"))) == 1
    ans = e2e["first_answers"]
    flows = e2e["flows"]
    assert len(ans) == len(flows) and ans["row"].tolist() == list(range(len(flows)))
    assert "Label" not in ans.columns  # the true label is never passed on
    invalid = ans["reason"] == "invalid values (negative, missing or infinite)"
    assert invalid.tolist() == [i in (0, 20) for i in range(len(flows))]  # the two rows with a negative value
    assert (ans.loc[invalid, "answer"] == C.IDK).all()
    # the far-away flows are flagged by the gate and get "I do not know"
    spoof = ans.iloc[21:]
    assert spoof["gate flagged"].all() and (spoof["answer"] == C.IDK).all()


def test_answers_file_was_replaced_with_a_backup(e2e):
    out = e2e["out"]
    backups = list(out.parent.glob("answers.csv.bak-*"))
    assert len(backups) == 1
    assert pd.read_csv(backups[0]).equals(e2e["first_answers"])
    assert len(pd.read_csv(out)) == len(e2e["flows"])


def test_infer_refuses_missing_inputs():
    infer = runpy.run_path(str(SRC / "infer.py"))  # not as __main__: only the functions
    with pytest.raises(SystemExit, match="input files not found"):
        infer["input_files"](["no/such/file.csv"])


def test_out_must_be_inside_the_current_folder(tmp_path, monkeypatch):
    infer = runpy.run_path(str(SRC / "infer.py"))
    safe_path = infer["safe_path"]
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    assert safe_path("answers.csv") == (work / "answers.csv").resolve()
    assert safe_path("sub/../answers.csv") == (work / "answers.csv").resolve()
    for bad in ["../answers.csv", str(tmp_path / "answers.csv"), str(tmp_path / "work-other" / "answers.csv")]:
        with pytest.raises(SystemExit, match="outside the folder"):
            safe_path(bad)


def test_infer_keeps_the_file_when_the_answer_is_no(tmp_path, monkeypatch):
    infer = runpy.run_path(str(SRC / "infer.py"))
    out = tmp_path / "answers.csv"
    out.write_text("old")
    monkeypatch.setattr("builtins.input", lambda prompt="": "n")
    assert not infer["may_replace"](out, yes=False)
    assert infer["may_replace"](out, yes=True)
    assert infer["may_replace"](tmp_path / "new.csv", yes=False)


def test_run_is_refused_without_permission(e2e, monkeypatch):
    """Existing results and no --yes and no terminal: nothing runs."""
    monkeypatch.setattr(C, "OUT", e2e["dirs"]["OUT"])
    monkeypatch.setattr(C, "FIG_DIR", e2e["dirs"]["FIG_DIR"])
    monkeypatch.setattr("sys.stdin", None)
    ran = []
    assert not safeguard.run_safely(lambda: ran.append(1), yes=False)
    assert not ran


def test_data_audit(e2e):
    a = e2e["audit"]
    n_files = sum(len(f) for f in FILES.values()) + len(DROPPED_FILES)
    assert a["files"] == n_files + 1 and a["files with a header row"] == n_files
    assert a["files without a header row"] == [{"file": "Recon/Recon-PingSweep1.pcap_Flow.csv", "rows": 2}]
    assert a["distinct headers"] == 1 and a["Label values"] == sorted(
        {data.label_of(Path(n)) for f in FILES.values() for n, _ in f} | {data.label_of(Path(n)) for _, n in DROPPED_FILES})
    assert a["flows of the dropped sub-labels"] == {data.label_of(Path(n)): 5 for _, n in DROPPED_FILES}
    # one zero-duration flow per file, and its two rates are exactly the undefined values
    assert a["zero duration"] == n_files and a["zero duration is exactly the undefined rates"]
    assert a["0 in every flow"] == ["Unused Flag"]
    assert a["protocols"] == [1, 6, 17]
    kept = a["per sub-label"]["BenignTraffic"]
    assert kept["files"] == 2 and kept["flows"] == 2 * ROWS_PER_FILE
    assert kept["flows kept by the cleaning"] == 2 * (ROWS_PER_FILE - 1)  # one negative row per file
    assert a["flows kept by the cleaning (sub-labels used)"] == sum(
        len(f) * (ROWS_PER_FILE - 1) for f in FILES.values())
