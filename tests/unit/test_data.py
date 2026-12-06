"""Labels, cleaning, sampling and the time split (k_plus_1.data)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from k_plus_1.config import IDENTIFIERS
from k_plus_1.data import clean, has_header, label_of, split_cap, time_split


@pytest.mark.parametrize("name, label", [
    ("DoS-SYN_Flood3.pcap_Flow.csv", "DoS-SYN_Flood"),
    ("DDoS-ICMP_Flood12.pcap_Flow.csv", "DDoS-ICMP_Flood"),
    ("BenignTraffic.pcap_Flow.csv", "BenignTraffic"),
    ("Recon-PortScan_2.pcap_Flow.csv", "Recon-PortScan"),
])
def test_label_of(name, label):
    assert label_of(Path(name)) == label


def test_has_header(tmp_path):
    good, bad = tmp_path / "good.csv", tmp_path / "bad.csv"
    good.write_text("Flow ID,Src IP\n1,2\n")
    bad.write_text("1,2\n3,4\n")
    assert has_header(good) and not has_header(bad)


def flows(rows):
    """A small CICFlowMeter-like table: the identifiers, Protocol and three features."""
    base = {c: "x" for c in IDENTIFIERS}
    base["Timestamp"] = "22/07/2022 04:00:53 PM"
    return pd.DataFrame([{**base, **r} for r in rows])


def test_clean():
    df = flows([
        {"Protocol": 6, "Flow Duration": 0, "Flow Bytes/s": np.inf, "Flow Packets/s": np.nan, "Tot Fwd Pkts": 1},
        {"Protocol": 17, "Flow Duration": 10, "Flow Bytes/s": 5.0, "Flow Packets/s": 2.0, "Tot Fwd Pkts": -1},
        {"Protocol": 1, "Flow Duration": 10, "Flow Bytes/s": 5.0, "Flow Packets/s": 2.0, "Tot Fwd Pkts": 3},
    ])
    feats, ts, dropped = clean(df)
    assert dropped == 1  # the row with a negative value
    assert feats.index.tolist() == [0, 2]
    # zero duration: the two rates are set to 0 instead of inf / NaN
    assert feats.loc[0, ["Flow Bytes/s", "Flow Packets/s"]].tolist() == [0.0, 0.0]
    assert feats[["Protocol TCP", "Protocol UDP", "Protocol ICMP"]].to_numpy().tolist() == [[1, 0, 0], [0, 0, 1]]
    assert "Protocol" not in feats and not set(IDENTIFIERS) & set(feats.columns)
    assert ts.iloc[0] == pd.Timestamp("2022-07-22 16:00:53")


def test_split_cap_shares_the_rest_of_small_labels():
    sizes = pd.Series({"a": 10, "b": 1000, "c": 1000})
    alloc = split_cap(sizes, 310)
    assert alloc == {"a": 10, "b": 150, "c": 150}
    assert sum(split_cap(pd.Series({"a": 5, "b": 7}), 100).values()) == 12  # cap above the total: all rows


def test_time_split_by_time_within_each_label():
    n = 10
    df = pd.DataFrame({"Label": ["A"] * n + ["B"] * n,
                       "ts": list(pd.date_range("2024-01-01", periods=n, freq="h")[::-1]) * 2,
                       "file": 0, "pos": list(range(n)) * 2})
    out = time_split(df)
    for lab in ["A", "B"]:
        part = out[out["Label"] == lab]
        assert part["split"].value_counts().to_dict() == {"train": 6, "val": 2, "test": 2}
        # every train row is earlier than every val row, and every val row earlier than every test row
        assert part.loc[part["split"] == "train", "ts"].max() < part.loc[part["split"] == "val", "ts"].min()
        assert part.loc[part["split"] == "val", "ts"].max() < part.loc[part["split"] == "test", "ts"].min()
