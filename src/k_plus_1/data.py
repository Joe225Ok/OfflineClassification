"""Section 1: the data, built from the raw CSV files.

The label comes from the folder (category) and the file name (sub-label). Every file is cleaned the same way. Pass 1
keeps only a hash, the label and the position of each cleaned row, so all ~28 million flows fit in memory. Then the
capped sampling per category and the held-out Spoofing rows. Pass 2 re-reads the files and pulls the selected rows.
Last, the time split within each sub-label (earliest 60% train, next 20% validation, latest 20% test). The tables are
cached in data/cache/ as parquet files.
"""
import re
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C
from .cache import atomic
from .config import (CAPS, CATEGORIES, CLASS_INDEX, DROPPED_LABELS, FOLDER_TO_CATEGORY, IDENTIFIERS, K, NON_FEATURES,
                     PROTOCOLS, QUICK, QUICK_ROWS, QUICK_SIZES, RAW_DIR, SEED, SPLIT_SHARES, TS_FORMAT)


def label_of(path):
    """Sub-label from the file name, e.g. 'DoS-SYN_Flood3.pcap_Flow.csv' -> 'DoS-SYN_Flood'."""
    return re.sub(r"\d+$", "", path.name.removesuffix(".pcap_Flow.csv")).rstrip("-_ ")


def has_header(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.readline().startswith("Flow ID,")


def read_flows(path):
    return pd.read_csv(path, nrows=QUICK_ROWS) if QUICK else pd.read_csv(path, engine="pyarrow")


def clean(df):
    """Cleaned features (float64) and timestamps of the rows kept, and the number of rows dropped."""
    zero = df["Flow Duration"] == 0
    df.loc[zero, ["Flow Bytes/s", "Flow Packets/s"]] = 0.0
    for name, number in PROTOCOLS.items():
        df[f"Protocol {name}"] = (df["Protocol"] == number).astype(np.float64)
    ts = pd.to_datetime(df["Timestamp"], format=TS_FORMAT)
    feats = df.drop(columns=IDENTIFIERS + ["Protocol"]).astype(np.float64)
    keep = ~(feats < 0).any(axis=1).to_numpy()
    feats, ts = feats[keep], ts[keep]
    assert np.isfinite(feats.to_numpy()).all(), "unexpected NaN/inf left after cleaning"
    return feats, ts, int((~keep).sum())


def split_cap(sizes, cap):
    """Split cap evenly across sub-labels. A sub-label below its share takes all its rows and the remainder is
    shared among the larger ones."""
    alloc, remaining = {}, cap
    sizes = sizes.sort_values(kind="stable")  # ties keep label order
    for i, (label, size) in enumerate(sizes.items()):
        alloc[label] = min(size, remaining // (len(sizes) - i))
        remaining -= alloc[label]
    return alloc


def capped_sample(pool, categories, label_names):
    picked, plan = [], []
    for cat in categories:
        in_cat = pool[pool["category"] == cat]
        sizes = in_cat["label"].value_counts().sort_index()  # fixed label order
        alloc = sizes.to_dict() if CAPS[cat] is None else split_cap(sizes, CAPS[cat])
        for label, n in alloc.items():
            picked.append(in_cat[in_cat["label"] == label].sample(n=n, random_state=SEED))
            plan.append((cat, label_names[label], sizes[label], n))
    return pd.concat(picked), pd.DataFrame(plan, columns=["category", "label", "available", "sampled"])


def time_split(df):
    """Within each sub-label: the earliest 60% of rows (by timestamp, then file and row) are 'train', the next 20%
    'val' and the latest 20% 'test'."""
    df = df.sort_values(["Label", "ts", "file", "pos"], kind="stable").reset_index(drop=True)
    rank = df.groupby("Label").cumcount().to_numpy()
    n = df.groupby("Label")["Label"].transform("size").to_numpy()
    cut_train, cut_val = np.round(n * SPLIT_SHARES["train"]), np.round(n * (SPLIT_SHARES["train"] + SPLIT_SHARES["val"]))
    df["split"] = np.where(rank < cut_train, "train", np.where(rank < cut_val, "val", "test"))
    return df


def list_files():
    """The CSV files used, with their sub-label and category. Files without a header row and the dropped sub-labels
    are left out (and listed)."""
    all_files = sorted(p for p in RAW_DIR.rglob("*.csv"))
    files = [p for p in all_files if has_header(p) and label_of(p) not in DROPPED_LABELS]
    print(f"{len(all_files)} CSV files; skipped (no header row):",
          [str(p.relative_to(RAW_DIR)) for p in all_files if not has_header(p)])
    for lab, why in DROPPED_LABELS.items():
        n_files = sum(label_of(p) == lab for p in all_files)
        assert n_files, f"no file for dropped sub-label {lab}"
        print(f"dropped sub-label {lab} ({n_files} files): {why}")
    file_label = [label_of(p) for p in files]
    file_category = [FOLDER_TO_CATEGORY[p.relative_to(RAW_DIR).parts[0]] for p in files]
    label_category = {lab: cat for lab, cat in zip(file_label, file_category)}
    assert all(label_category[lab] == cat for lab, cat in zip(file_label, file_category)), "a sub-label in two categories"
    return {"files": files, "label": file_label, "category": file_category, "label_names": sorted(set(file_label)),
            "label_category": label_category}


def build_data(src):
    """Passes 1 and 2, the capped sampling and the time split. Writes the parquet files and returns the sampling plan.
    src is the result of list_files()."""
    files, file_label, label_names = src["files"], src["label"], src["label_names"]

    # Pass 1: hash, label, timestamp and position of every cleaned row
    t0 = time.time()
    parts, dropped = [], {}
    for i, path in enumerate(files):
        feats, ts, n_dropped = clean(read_flows(path))
        dropped[file_label[i]] = dropped.get(file_label[i], 0) + n_dropped
        parts.append(pd.DataFrame({
            "hash": pd.util.hash_pandas_object(feats, index=False).to_numpy(),
            "label": np.int16(label_names.index(file_label[i])), "file": np.int16(i),
            "pos": feats.index.to_numpy(dtype=np.int32)}))
        print(f"\rpass 1: {i + 1:3}/{len(files)} files, {time.time() - t0:4.0f}s", end="")
    print()
    rows = pd.concat(parts, ignore_index=True)
    del parts, feats, ts
    rows["category"] = np.array([src["label_category"][lab] for lab in label_names])[rows["label"]]
    print(f"{len(rows):,} flows kept; dropped for a negative value:", {k: v for k, v in dropped.items() if v} or "none")
    pd.Series(dropped, name="rows dropped (negative value)").to_csv(C.OUT / "cleaning_dropped.csv")

    # Capped sampling of the raw known-traffic rows, then the held-out Spoofing rows
    sample, plan = capped_sample(rows[rows["category"].isin(CATEGORIES)], CATEGORIES, label_names)
    spoof_pool = rows[rows["category"] == "Spoofing"].drop_duplicates("hash", keep="first")
    seen = spoof_pool["hash"].isin(sample["hash"].unique())
    spoof, plan_s = capped_sample(spoof_pool[~seen], ["Spoofing"], label_names)
    print(f"Spoofing: {int((rows['category'] == 'Spoofing').sum()):,} flows, {len(spoof_pool):,} distinct vectors, "
          f"{int(seen.sum()):,} removed as also in the sampled data")
    plan = pd.concat([plan, plan_s])
    plan.to_csv(C.OUT / "sampling_plan.csv", index=False)
    del rows, spoof_pool

    # Pass 2: pull the selected rows' features and timestamps
    tables = {"raw": sample, "spoofing": spoof}
    picked = {name: [] for name in tables}
    want = {name: set(sel["file"].unique()) for name, sel in tables.items()}
    t0 = time.time()
    for i, path in enumerate(files):
        if not any(i in w for w in want.values()):
            continue
        feats, ts, _ = clean(read_flows(path))
        for name, sel in tables.items():
            pos = sel.loc[sel["file"] == i, "pos"].to_numpy()
            if len(pos):
                picked[name].append(feats.loc[pos].assign(ts=ts.loc[pos].to_numpy(), Label=file_label[i],
                                                          file=np.int16(i), pos=pos))
        print(f"\rpass 2: {i + 1:3}/{len(files)} files, {time.time() - t0:4.0f}s", end="")
    print()
    for name, sel in tables.items():
        out = pd.concat(picked[name], ignore_index=True)
        out = out.merge(sel[["file", "pos", "hash", "category"]], on=["file", "pos"], validate="one_to_one")
        out["category"] = out["category"].astype(str)
        out["attack"] = (out["category"] != "Benign").astype(np.int8)
        assert len(out) == len(sel)
        tables[name] = out
    del picked, feats, ts

    # Time split within each sub-label, then save (rows shuffled so that no file or label order is left)
    tables["raw"] = time_split(tables["raw"])
    for name, d in [("raw", tables["raw"]), ("spoofing", tables["spoofing"])]:
        with atomic(C.PARQUET[name]) as tmp:
            d.sample(frac=1, random_state=SEED).reset_index(drop=True).to_parquet(tmp, index=False)
    for name in ["train", "val", "test"]:
        d = tables["raw"][tables["raw"]["split"] == name]
        with atomic(C.PARQUET[name]) as tmp:
            d.sample(frac=1, random_state=SEED).reset_index(drop=True).to_parquet(tmp, index=False)
    del tables
    print("data saved to", C.DATA_OUT)
    return plan


def load_or_build():
    """Build the data unless it is cached. Returns the sampled rows (label, category, hash, timestamp, split) and a
    table of the rows per category."""
    src = list_files()
    if all(p.exists() for p in C.PARQUET.values()):
        print("data loaded from", C.DATA_OUT)
        plan = None
    else:
        plan = build_data(src)
    raw = pd.read_parquet(C.PARQUET["raw"], columns=["Label", "category", "hash", "ts", "split"])
    print(f"{len(raw):,} sampled rows, {raw['hash'].nunique():,} distinct feature vectors "
          f"({1 - raw['hash'].nunique() / len(raw):.1%} redundant copies kept)")
    summary = (plan.groupby("category", sort=False)[["available", "sampled"]].sum() if plan is not None
               else raw["category"].value_counts().to_frame("sampled"))
    return raw, summary


def time_split_check(raw):
    """Rows and time span of each split per sub-label. Checks that within each sub-label no row of a split is later
    than the next split, and prints the share of validation and test rows with an exact copy in training."""
    span = (raw.groupby(["category", "Label", "split"], sort=True)["ts"].agg(["size", "min", "max"])
            .unstack("split").swaplevel(axis=1).sort_index(axis=1, level=0))
    span = span.reindex(columns=["train", "val", "test"], level=0)
    for a, b in [("train", "val"), ("val", "test")]:  # within each sub-label, no row of a split is later than the next split
        edge = pd.concat([raw[raw["split"] == a].groupby("Label")["ts"].max().rename("a"),
                          raw[raw["split"] == b].groupby("Label")["ts"].min().rename("b")], axis=1).dropna()
        assert (edge["a"] <= edge["b"]).all(), (a, b)
    train_hashes = set(raw.loc[raw["split"] == "train", "hash"])
    copies = {p: raw.loc[raw["split"] == p, "hash"].isin(train_hashes).mean() for p in ["val", "test"]}
    by_class = raw[raw["split"] == "test"].assign(copy=lambda d: d["hash"].isin(train_hashes)).groupby("category")["copy"].mean()
    print("share with an exact copy in training:", {k: round(float(v), 4) for k, v in copies.items()})
    print("test rows with an exact copy in training, per class:", by_class.round(4).to_dict())
    return span


def maybe_small(df, n):
    """The full table, or n random rows in a smoke test."""
    return df.sample(n=min(n, len(df)), random_state=SEED).reset_index(drop=True) if QUICK else df


def load_frames():
    """The five parts used from here on: train, cal and thr (the two validation halves, stratified by sub-label),
    test and spoofing. Each gets y, the class index (-1 for Spoofing). Returns (frames, the cleaned feature names,
    a summary table of the parts)."""
    sp = {p: maybe_small(pd.read_parquet(C.PARQUET[p]), n) for p, n in QUICK_SIZES}
    features = [c for c in sp["train"].columns if c not in NON_FEATURES]  # the cleaned raw features
    labels = sp["val"]["Label"]
    cal_idx, thr_idx = train_test_split(np.arange(len(labels)), test_size=0.5, random_state=SEED,
                                        stratify=labels if labels.value_counts().min() >= 2 else None)
    parts = {"train": sp["train"], "cal": sp["val"].iloc[cal_idx], "thr": sp["val"].iloc[thr_idx], "test": sp["test"],
             "spoofing": sp["spoofing"]}
    frames, summary = {}, []
    for p, f in parts.items():
        f = f.reset_index(drop=True)
        f["y"] = f["category"].map(CLASS_INDEX).fillna(-1).astype(int)  # -1: not a known class (Spoofing)
        assert (f["y"] >= 0).all() == (p != "spoofing"), p
        frames[p] = f
        summary.append({"part": p, "rows": len(f), **f["category"].value_counts(normalize=True).to_dict()})
    assert set(frames["train"]["y"]) == set(range(K)), "every known class must be in training"
    print(f"{len(features)} cleaned features")
    summary = pd.DataFrame(summary).set_index("part")[["rows", *CATEGORIES, "Spoofing"]].fillna(0).round(4)
    return frames, features, summary
