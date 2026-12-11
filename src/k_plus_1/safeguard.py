"""Protects the results and figures from being overwritten by mistake or by a run that fails.

1. Before the run: the existing files that the run will replace are listed, and the user is asked yes or no. With
   --yes the question is skipped. Without a terminal to ask in, the run stops unless --yes is given.
2. The run writes its results and figures into a staging folder (data/.staging/), which starts as a copy of the
   current results and figures. So the files in data/results/ and data/figures/ are not touched while it runs.
3. If the run succeeds: the files it replaces are first copied to data/backup/<time>/, then the new files are moved
   in. If this step fails half way, the backup is put back and files that were new are removed.
4. If the run fails: the staging folder is deleted and nothing in data/results/ or data/figures/ has changed.

Caches (data/cache/) and fitted models (data/models/) are only written when they are missing, never overwritten.
They are written to a temporary file and renamed when complete (cache.atomic), so a failed run leaves no broken file.
In a smoke test (QUICK), all outputs share one folder, so that whole folder is staged.
"""
import hashlib
import os
import shutil
import sys
import time

from . import config as C

# Files every run writes, by folder role
ALWAYS = {"results": ["gate.csv", "thresholds.csv", "known_traffic.csv", "bootstrap.csv", "covered_metrics.csv",
                      "covered_per_class.csv", "per_class.csv", "per_label.csv", "held_out_spoofing.csv",
                      "spoofing_answers.csv", "gate_spoofing.csv", "calibration.csv", "standard_metrics.csv",
                      "confusion.csv"],
          "figures": ["gates_spoofing.png", "confusion_forced.png", "confusion_k_plus_1.png", "confusion_covered.png"]}
WHEN_DATA_REBUILT = ["cleaning_dropped.csv", "sampling_plan.csv"]   # written only when data/cache is rebuilt
WHEN_SELECTION_REDONE = ["feature_selection.csv"]                    # written only when selected_features.json is missing


def protected_dirs():
    """The real folders this module protects: results and figures (the same folder in a smoke test)."""
    dirs = C.output_dirs()
    return list(dict.fromkeys([dirs["results"], dirs["figures"]]))


def files_to_replace():
    """Existing files the coming run will overwrite."""
    names = [C.OUT / n for n in ALWAYS["results"]] + [C.FIG_DIR / n for n in ALWAYS["figures"]]
    if not all(p.exists() for p in C.PARQUET.values()):
        names += [C.OUT / n for n in WHEN_DATA_REBUILT]
    if not (C.OUT / "selected_features.json").exists():
        names += [C.OUT / n for n in WHEN_SELECTION_REDONE]
    return [p for p in dict.fromkeys(names) if p.exists()]


def ask(existing, yes):
    """True if the run may go on."""
    if not existing:
        return True
    print(f"This run will replace {len(existing)} existing files (a backup is kept in {C.ROOT / 'data' / 'backup'}):")
    for p in existing:
        print("  ", p.relative_to(C.ROOT) if p.is_relative_to(C.ROOT) else p)
    if yes:
        print("--yes given: going on without asking.")
        return True
    if not sys.stdin or not sys.stdin.isatty():
        print("No terminal to ask in. Run again with --yes to allow the overwrite.")
        return False
    try:
        return input("Overwrite these files? [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:  # no answer can be read: treat as no
        print("\nNo answer could be read. Run again with --yes to allow the overwrite.")
        return False


def snapshot(folder):
    """(size, modification time, content hash) of each file in a folder (files only, not sub-folders).
    The hash matters when a run rewrites a file with the same size within one tick of the file clock: size and
    time then look unchanged, but the content does not."""
    return {p.name: (p.stat().st_size, p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest())
            for p in folder.iterdir() if p.is_file()}


def promote(staged, real, backup):
    """Move the files the run wrote from `staged` into `real`, after copying the files they replace to `backup`.
    On any failure the backup is put back and new files are removed."""
    replaced, added = [], []
    try:
        for name, src in staged.items():
            dst = real / name
            if dst.exists():
                backup.mkdir(parents=True, exist_ok=True)
                shutil.copy2(dst, backup / name)
                replaced.append(name)
            else:
                added.append(name)
            shutil.copy2(src, dst.with_name(dst.name + ".tmp"))
            os.replace(dst.with_name(dst.name + ".tmp"), dst)
    except BaseException:
        for name in replaced:
            shutil.copy2(backup / name, real / name)
        for name in added:
            (real / name).unlink(missing_ok=True)
        for name in staged:
            (real / (name + ".tmp")).unlink(missing_ok=True)
        print(f"replacing the files in {real} failed: the previous files were put back")
        raise
    return replaced, added


def remove_staging(staging_root):
    """Delete this run's staging folder, and data/.staging/ itself when it is empty."""
    shutil.rmtree(staging_root, ignore_errors=True)
    if staging_root.parent.exists() and not any(staging_root.parent.iterdir()):
        staging_root.parent.rmdir()


def run_safely(run, yes=False):
    """Run `run()` with the overwrite question, staging, backup and restore. Returns True on success."""
    if not ask(files_to_replace(), yes):
        print("Stopped: nothing was changed.")
        return False

    stamp = time.strftime("%Y%m%d-%H%M%S")
    staging_root = C.ROOT / "data" / ".staging" / stamp
    backup_root = C.ROOT / "data" / "backup" / stamp
    real_dirs = protected_dirs()
    stage = {d: staging_root / f"dir{i}" for i, d in enumerate(real_dirs)}
    before = {}
    for real, staged in stage.items():
        staged.mkdir(parents=True)
        if real.exists():
            for p in real.iterdir():
                if p.is_file():
                    shutil.copy2(p, staged / p.name)
        before[real] = snapshot(staged)

    C.redirect(stage)
    try:
        run()
    except BaseException:
        remove_staging(staging_root)
        print("\nThe run failed. The staged files were deleted. Nothing in", ", ".join(map(str, real_dirs)),
              "was changed.")
        raise
    finally:
        C.redirect({staged: real for real, staged in stage.items()})

    done = []
    try:
        for i, (real, staged) in enumerate(stage.items()):
            now = snapshot(staged)
            written = {n: staged / n for n, info in now.items() if before[real].get(n) != info}
            real.mkdir(parents=True, exist_ok=True)
            done.append((real, *promote(written, real, backup_root / f"dir{i}"), backup_root / f"dir{i}"))
    except BaseException:
        for real, replaced, added, backup in done:  # put back the folders already promoted
            for name in replaced:
                shutil.copy2(backup / name, real / name)
            for name in added:
                (real / name).unlink(missing_ok=True)
        raise
    finally:
        remove_staging(staging_root)

    for real, replaced, added, backup in done:
        print(f"{real}: {len(replaced)} files replaced, {len(added)} new"
              + (f" (previous versions in {backup})" if replaced else ""))
    return True
