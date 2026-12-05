"""Fitted models are saved in data/models/ and reused on rerun.

File names carry K and a short tag of the selected feature list, so a different selection never loads a stale model.
Every cache file is written to a temporary file first and renamed when it is complete, so a run that stops half way
never leaves a broken cache behind.
"""
import contextlib
import hashlib
import os
import time

import joblib

from . import config as C
from .config import K


@contextlib.contextmanager
def atomic(path):
    """Yield a temporary path next to `path`. On success it replaces `path`. On failure it is deleted."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def cached(name, fit):
    """Load a fitted model, or fit and save it."""
    path = C.MODEL_DIR / f"{name}.joblib"
    if path.exists():
        return joblib.load(path)
    t0 = time.time()
    model = fit()
    with atomic(path) as tmp:
        joblib.dump(model, tmp)
    print(f"{name}: fitted in {time.time() - t0:.0f}s")
    return model


def fs_tag(selected):
    """Tag of the selected feature list."""
    return hashlib.sha1(",".join(selected).encode()).hexdigest()[:8]


def model_name(kind, selected):
    return f"{kind}_k{K}_fe_{fs_tag(selected)}"
