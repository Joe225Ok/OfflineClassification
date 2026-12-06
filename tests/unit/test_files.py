"""Safe file writing: the cache (k_plus_1.cache), the safeguard (k_plus_1.safeguard) and input cleaning for
inference (k_plus_1.deploy.prepare)."""
import shutil

import numpy as np
import pandas as pd
import pytest

from k_plus_1 import config as C
from k_plus_1 import safeguard
from k_plus_1.cache import atomic, cached, fs_tag, model_name
from k_plus_1.deploy import prepare


# --------------------------------------------------------------------------------------------------------- cache
def test_atomic_replaces_on_success(tmp_path):
    target = tmp_path / "f.txt"
    target.write_text("old")
    with atomic(target) as tmp:
        tmp.write_text("new")
    assert target.read_text() == "new" and not tmp.exists()


def test_atomic_keeps_the_old_file_on_failure(tmp_path):
    target = tmp_path / "f.txt"
    target.write_text("old")
    with pytest.raises(RuntimeError):
        with atomic(target) as tmp:
            tmp.write_text("half")
            raise RuntimeError("stopped")
    assert target.read_text() == "old" and not tmp.exists()


def test_cached_fits_once(tmp_outputs):
    calls = []

    def fit():
        calls.append(1)
        return {"model": 42}

    assert cached("m", fit) == {"model": 42}
    assert cached("m", fit) == {"model": 42}
    assert len(calls) == 1 and (tmp_outputs / "m.joblib").exists()


def test_model_name_depends_on_the_features():
    assert fs_tag(["a", "b"]) == fs_tag(["a", "b"]) != fs_tag(["b", "a"])
    assert model_name("mlp", ["a"]).startswith(f"mlp_k{C.K}_fe_")


# ------------------------------------------------------------------------------------------------------ safeguard
def test_ask_without_existing_files_or_with_yes():
    assert safeguard.ask([], yes=False)
    assert safeguard.ask([C.OUT / "x.csv"], yes=True)


def test_ask_without_a_terminal_stops(monkeypatch):
    monkeypatch.setattr("sys.stdin", None)
    assert not safeguard.ask([C.OUT / "x.csv"], yes=False)


def test_promote_backs_up_replaced_files(tmp_path):
    staged, real, backup = tmp_path / "staged", tmp_path / "real", tmp_path / "backup"
    for d in (staged, real):
        d.mkdir()
    (real / "a.csv").write_text("old a")
    (staged / "a.csv").write_text("new a")
    (staged / "b.csv").write_text("new b")
    replaced, added = safeguard.promote({n: staged / n for n in ("a.csv", "b.csv")}, real, backup)
    assert replaced == ["a.csv"] and added == ["b.csv"]
    assert (real / "a.csv").read_text() == "new a" and (real / "b.csv").read_text() == "new b"
    assert (backup / "a.csv").read_text() == "old a"


def test_promote_puts_files_back_on_failure(tmp_path, monkeypatch):
    staged, real, backup = tmp_path / "staged", tmp_path / "real", tmp_path / "backup"
    for d in (staged, real):
        d.mkdir()
    (real / "a.csv").write_text("old a")
    for n in ("a.csv", "b.csv", "c.csv"):
        (staged / n).write_text(f"new {n}")
    copy2 = shutil.copy2

    def failing_copy(src, dst):  # the disk "fails" when c.csv is copied in
        if str(src).endswith("c.csv"):
            raise OSError("disk full")
        return copy2(src, dst)

    monkeypatch.setattr(shutil, "copy2", failing_copy)
    with pytest.raises(OSError):
        safeguard.promote({n: staged / n for n in ("a.csv", "b.csv", "c.csv")}, real, backup)
    assert (real / "a.csv").read_text() == "old a"   # put back
    assert not (real / "b.csv").exists()             # new file removed
    assert not list(real.glob("*.tmp"))


# ---------------------------------------------------------------------------------------------- deploy.prepare
FEATURES = ["Flow Duration", "Flow Bytes/s", "Flow Packets/s", "Protocol TCP", "Protocol UDP", "Protocol ICMP"]


def test_prepare_cleans_like_training_and_marks_invalid_rows():
    df = pd.DataFrame({"Protocol": [6, 17, 1], "Flow Duration": [0, 5, 5], "Flow Bytes/s": [np.inf, -1.0, "abc"],
                       "Flow Packets/s": [np.nan, 1.0, 2.0]})
    feats, invalid = prepare(df, FEATURES)
    assert feats.loc[0, ["Flow Bytes/s", "Flow Packets/s"]].tolist() == [0.0, 0.0]
    assert feats.loc[0, "Protocol TCP"] == 1.0 and feats.loc[2, "Protocol ICMP"] == 1.0
    assert invalid.tolist() == [False, True, True]  # a negative value, and a value that is not a number
    assert len(feats) == 3  # no row is dropped


def test_prepare_refuses_missing_columns():
    with pytest.raises(SystemExit, match="columns missing"):
        prepare(pd.DataFrame({"Flow Duration": [1]}), FEATURES)
