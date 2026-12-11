"""Recompute the data audit (section 0 of the notebook) from the raw files: data/results/data_audit.json.

    python src/audit_data.py

It reads every CSV file of data/raw/Flow_Based_CIC-IoT-IDAD-Dataset-2024/ once (about 3 minutes on an 8-core machine)
and changes nothing in the data. See k_plus_1/audit.py for what it counts.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from k_plus_1 import audit  # noqa: E402

if __name__ == "__main__":
    audit.audit()
