"""Run the whole K+1 pipeline end to end: data, feature selection, gate, models, thresholds and every result table
and figure.

    python src/run_all.py           # asks before it replaces existing results or figures
    python src/run_all.py --yes     # replaces them without asking (a backup is still kept)
    QUICK=<folder> python src/run_all.py --yes   # smoke test: small samples, every output in <folder>

Existing results are never changed by a run that fails. A run writes into a staging folder first. Only when it
succeeds are the old files copied to data/backup/<time>/ and replaced (see k_plus_1/safeguard.py). Cached data and
fitted models are reused. Delete data/cache, data/models and data/results/selected_features.json to recompute them.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from k_plus_1 import pipeline, safeguard  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-y", "--yes", action="store_true", help="replace existing results and figures without asking")
    args = parser.parse_args()
    ok = safeguard.run_safely(pipeline.run, yes=args.yes)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
