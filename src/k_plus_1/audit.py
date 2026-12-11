"""Section 0: the data audit, recomputed from the raw files.

One pass over every CSV file of data/raw/Flow_Based_CIC-IoT-IDAD-Dataset-2024/. It counts the files, headers, rows,
labels, missing, infinite, negative and always-zero values, protocols and durations, and the rows the cleaning keeps
(the same label_of, has_header and clean as section 1). The result is written to data/results/data_audit.json. Every
audit number in section 0 of the notebook and in the report comes from this file. Nothing here changes the data.
"""
import json
import time

import numpy as np
import pandas as pd

from . import config as C
from .cache import atomic
from .config import DROPPED_LABELS, IDENTIFIERS, TS_FORMAT
from .data import clean, has_header, label_of


def audit():
    """Run the audit over the raw files. Returns the result as a dict (also written to data_audit.json)."""
    raw_dir = C.RAW_DIR
    files = sorted(raw_dir.rglob("*.csv"))
    if not files:
        raise SystemExit(f"no CSV files in {raw_dir}: download the dataset first (see README.md)")
    t0 = time.time()
    per_label, headers, no_header, label_values = {}, set(), [], set()
    nan, inf, neg, nonzero = {}, {}, {}, set()
    columns = None
    total = {"zero duration": 0, "zero duration is exactly the undefined rates": True, "protocols": set(),
             "longest flow (microseconds)": 0.0, "rows with a negative value": {}}
    for i, path in enumerate(files):
        rel, lab = path.relative_to(raw_dir), label_of(path)
        if not has_header(path):
            with open(path, encoding="utf-8", errors="replace") as f:
                no_header.append({"file": rel.as_posix(), "rows": sum(1 for _ in f)})
            continue
        df = pd.read_csv(path, engine="pyarrow")
        headers.add(tuple(df.columns))
        label_values |= set(df["Label"].astype(str).unique())
        ts = pd.to_datetime(df["Timestamp"], format=TS_FORMAT)  # fails if a timestamp has another format
        num = df.drop(columns=IDENTIFIERS).select_dtypes("number")
        columns = columns or [c for c in num.columns if c != "Protocol"]
        for c in columns:
            v = num[c].to_numpy(dtype=np.float64)
            nan[c] = nan.get(c, 0) + int(np.isnan(v).sum())
            inf[c] = inf.get(c, 0) + int(np.isinf(v).sum())
            neg[c] = neg.get(c, 0) + int((v < 0).sum())
            if (np.nan_to_num(v, nan=0.0) != 0).any():
                nonzero.add(c)
        zero = (df["Flow Duration"] == 0).to_numpy()
        undefined = ~np.isfinite(df[["Flow Bytes/s", "Flow Packets/s"]].to_numpy(dtype=np.float64))
        total["zero duration"] += int(zero.sum())
        total["zero duration is exactly the undefined rates"] &= bool((undefined.all(axis=1) == zero).all()
                                                                      and (undefined.any(axis=1) == zero).all())
        total["protocols"] |= {int(p) for p in df["Protocol"].unique()}
        total["longest flow (microseconds)"] = max(total["longest flow (microseconds)"], float(df["Flow Duration"].max()))
        n_neg = int((num < 0).any(axis=1).sum())
        if n_neg:
            total["rows with a negative value"][lab] = total["rows with a negative value"].get(lab, 0) + n_neg
        r = per_label.setdefault(lab, {"folder": rel.parts[0], "files": 0, "flows": 0, "first flow": None,
                                       "last flow": None, "flows kept by the cleaning": 0})
        r["files"] += 1
        r["flows"] += len(df)
        first, last = str(ts.min().date()), str(ts.max().date())
        r["first flow"] = min(r["first flow"] or first, first)
        r["last flow"] = max(r["last flow"] or last, last)
        if lab not in DROPPED_LABELS:
            r["flows kept by the cleaning"] += len(clean(df)[0])
        print(f"\raudit: {i + 1:3}/{len(files)} files, {time.time() - t0:4.0f}s", end="")
    print()
    total["protocols"] = sorted(total["protocols"])
    result = {
        "files": len(files), "files with a header row": len(files) - len(no_header),
        "distinct headers": len(headers), "columns": len(next(iter(headers))) if headers else 0,
        "files without a header row": no_header, "Label values": sorted(label_values),
        "empty folders": sorted(d.relative_to(raw_dir).as_posix() for d in raw_dir.rglob("*")
                                if d.is_dir() and not any(d.iterdir())),
        "flows (files with a header row)": sum(r["flows"] for r in per_label.values()),
        "flows kept by the cleaning (sub-labels used)": sum(r["flows kept by the cleaning"] for r in per_label.values()),
        "flows of the dropped sub-labels": {lab: per_label[lab]["flows"] for lab in DROPPED_LABELS if lab in per_label},
        "per sub-label": dict(sorted(per_label.items())),
        "NaN per column": {c: n for c, n in nan.items() if n},
        "infinite per column": {c: n for c, n in inf.items() if n},
        "negative per column": {c: n for c, n in neg.items() if n},
        "0 in every flow": [c for c in columns or [] if c not in nonzero],
        **total,
    }
    path = C.OUT / "data_audit.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic(path) as tmp:
        tmp.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print("audit written to", path)
    return result
