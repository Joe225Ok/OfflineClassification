"""Answer new flows with the fitted K+1 system: one of the 6 known classes, or "I do not know". Nothing is fitted.

    python src/infer.py --model XGBoost --out answers.csv flows.csv [more.csv | folder ...]
    python src/infer.py --model MLP --out answers.csv --yes flows.csv    # replace answers.csv without asking

Input: CICFlowMeter CSV files with the same columns as CIC IoT-DIAD 2024 (a folder means every *.csv in it). The rows
are cleaned with the training rules. A flow with a value no real flow can have (negative, missing or infinite) gets
"I do not know". Output: one row per input flow with its file, row number, identifiers (when present), the answer,
the reason, the top class and its probability, and whether the gate flagged it.

Needs the bundle written by src/export_model.py and the saved models in data/models/ (not in the repository).
If --out exists, you are asked before it is replaced, and the old file is kept as <name>.bak-<time>.
--out must be inside the folder the command is run from (after resolving ".." and links), so that a command
written by someone else, such as an AI agent, cannot overwrite files elsewhere.
"""
import argparse
import os
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from k_plus_1 import deploy  # noqa: E402
from k_plus_1.cache import atomic  # noqa: E402
from k_plus_1.config import MODELS  # noqa: E402


def input_files(paths):
    files = []
    for p in map(Path, paths):
        files += sorted(p.rglob("*.csv")) if p.is_dir() else [p]
    missing = [str(f) for f in files if not f.is_file()]
    if missing or not files:
        raise SystemExit(f"input files not found: {missing or paths}")
    return files


def safe_path(path):
    """The canonical path of `path`, if it is inside the folder the command is run from. Otherwise the command stops."""
    resolved = os.path.realpath(path)
    base_dir = os.path.realpath(os.getcwd())
    if resolved != base_dir and not resolved.startswith(base_dir + os.sep):
        raise SystemExit(f"--out {path!r} is outside the folder the command is run from ({base_dir})")
    return Path(resolved)


def may_replace(out, yes):
    """True if out may be written: it does not exist, --yes was given, or the user answers yes."""
    if not out.exists() or yes:
        return True
    try:
        reply = input(f"{out} exists. Replace it (the old file is kept as a backup)? [y/N] ")
    except EOFError:  # no terminal to ask: do not replace
        reply = ""
    return reply.strip().lower() in ("y", "yes")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", help="CSV files or folders of CSV files")
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--out", required=True, help="CSV file to write the answers to, inside the current folder")
    parser.add_argument("-y", "--yes", action="store_true", help="replace --out without asking (a backup is kept)")
    args = parser.parse_args()

    out = safe_path(args.out)
    files = input_files(args.inputs)
    if not may_replace(out, args.yes):
        print("nothing written:", out, "exists")
        sys.exit(1)
    system = deploy.load(args.model)
    parts = []
    for f in files:
        df = pd.read_csv(f, engine="pyarrow")
        res = deploy.answer(system, df)
        res.insert(0, "row", range(len(res)))
        res.insert(0, "file", str(f))
        parts.append(res)
    result = pd.concat(parts, ignore_index=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    with atomic(out) as tmp:  # written in full first, so a failure never leaves a half-written file
        result.to_csv(tmp, index=False)
        if out.exists():
            backup = out.with_name(f"{out.name}.bak-{time.strftime('%Y%m%d-%H%M%S')}")
            shutil.copy2(out, backup)
            print("old answers kept as", backup)
    print(f"{len(result):,} answers written to {out}")
    print(result["answer"].value_counts().to_string())


if __name__ == "__main__":
    main()
