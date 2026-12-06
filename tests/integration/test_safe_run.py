"""A whole run through the safeguard: staging, promotion and restore on failure (k_plus_1.safeguard.run_safely)."""
import pytest

from k_plus_1 import config as C
from k_plus_1 import safeguard


def test_run_safely_keeps_results_when_the_run_fails(tmp_outputs):
    (tmp_outputs / "gate.csv").write_text("agreed")

    def run():
        (C.OUT / "gate.csv").write_text("broken")
        raise RuntimeError("the run failed")

    with pytest.raises(RuntimeError):
        safeguard.run_safely(run, yes=True)
    assert (tmp_outputs / "gate.csv").read_text() == "agreed"
    assert C.OUT == tmp_outputs  # the folders point back to the real ones


def test_run_safely_promotes_a_good_run(tmp_outputs):
    (tmp_outputs / "gate.csv").write_text("old")

    def run():
        (C.OUT / "gate.csv").write_text("new")

    assert safeguard.run_safely(run, yes=True)
    assert (tmp_outputs / "gate.csv").read_text() == "new"
