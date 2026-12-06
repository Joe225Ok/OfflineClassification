"""Shared test settings: no test may write to the real data/ folders."""
import pytest

from k_plus_1 import config as C


@pytest.fixture(autouse=True)
def tmp_outputs(tmp_path, monkeypatch):
    """Point every output folder of the package at a temporary folder for the test. ROOT too: the safeguard puts its
    staging and backup folders under ROOT / "data"."""
    monkeypatch.setattr(C, "ROOT", tmp_path)
    for name in ("DATA_OUT", "OUT", "MODEL_DIR", "FIG_DIR"):
        monkeypatch.setattr(C, name, tmp_path)
    monkeypatch.setattr(C, "PARQUET", {n: tmp_path / f"{n}.parquet" for n in C.PARQUET})
    return tmp_path
