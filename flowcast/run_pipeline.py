"""FlowCast one-command pipeline runner (PRD: reproducible rerun).

Runs every stage in order, each as its own subprocess using the SAME Python
interpreter that launched this file, so the project venv is always used.

Usage (from the repo root, with the project venv active):
    python run_pipeline.py                  # everything
    python run_pipeline.py --list           # show stages and exit
    python run_pipeline.py --dry-run        # print commands, run nothing
    python run_pipeline.py --only export    # one stage
    python run_pipeline.py --from train_xgb_vol   # resume from a stage
    python run_pipeline.py --group data     # data | volume | travel_time | congestion | accident | cv | export | dl | dl_search
    python run_pipeline.py --include-search # also rerun the ~3 h GRU hyperparameter search
    python run_pipeline.py --skip svm_clf cv_volume
    python run_pipeline.py --keep-going     # do not stop at the first failure

Output of every stage is appended to reports/pipeline_run.log.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOG = ROOT / "reports" / "pipeline_run.log"
# Force UTF-8 in child processes so symbols (R², —) survive the pipe on Windows.
CHILD_ENV = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}

# (name, group, script, extra args)
STAGES = [
    # --- data (M1-M3) ---
    ("ingest",          "data",        "src/ingest.py",                   []),
    ("clean",           "data",        "src/clean.py",                    []),
    ("features",        "data",        "src/features.py",                 []),
    # --- volume regression ---
    ("linear_vol",      "volume",      "src/ml_models.py",                []),
    ("train_dt_vol",    "volume",      "src/train_decision_tree.py",      []),
    ("train_rf_vol",    "volume",      "src/train_random_forest.py",      []),
    ("train_xgb_vol",   "volume",      "src/train_xgboost.py",            []),
    # --- travel-time regression ---
    ("linear_tt",       "travel_time", "src/ml_models.py",                ["--target", "travel_time"]),
    ("train_dt_tt",     "travel_time", "src/train_decision_tree.py",      ["--target", "travel_time"]),
    ("train_rf_tt",     "travel_time", "src/train_random_forest.py",      ["--target", "travel_time"]),
    ("train_xgb_tt",    "travel_time", "src/train_xgboost.py",            ["--target", "travel_time"]),
    # --- congestion classification ---
    ("train_dt_clf",    "congestion",  "src/train_decision_tree_clf.py",  []),
    ("train_rf_clf",    "congestion",  "src/train_random_forest_clf.py",  []),
    ("train_xgb_clf",   "congestion",  "src/train_xgboost_clf.py",        []),
    ("svm_clf",         "congestion",  "src/train_svm_clf.py",            []),
    ("forecast_band",   "congestion",  "src/baseline_forecast_then_band.py", []),
    # --- accident risk ---
    ("accident_clf",    "accident",    "src/train_accident_clf.py",       []),
    # --- time-series CV stability ---
    ("cv_volume",       "cv",          "src/cv_stability.py",             ["--task", "volume"]),
    ("cv_travel_time",  "cv",          "src/cv_stability.py",             ["--task", "travel_time"]),
    ("cv_congestion",   "cv",          "src/cv_stability.py",             ["--task", "congestion"]),
    # --- export winners ---
    ("export",          "export",      "src/export_models.py",            []),
    # --- M6 deep learning (GRU volume forecaster) ---
    ("seq_check",       "dl",          "src/sequences.py",                []),
    ("dl_search",       "dl_search",   "src/dl_search.py",                []),   # optional, ~3 h
    ("dl_seeds",        "dl",          "src/dl_seeds.py",                 []),   # ~2 h
    ("dl_congestion",   "dl",          "src/dl_congestion_band.py",       []),
    ("export_dl",       "dl",          "src/export_dl_model.py",          []),
]

# Left out of a plain `python run_pipeline.py`; run with --group dl_search or --include-search.
OPTIONAL_GROUPS = {"dl_search"}


def cmd_for(script: str, extra: list[str]) -> list[str]:
    return [sys.executable, str(ROOT / script), *extra]


def select(args) -> list[tuple]:
    names = [s[0] for s in STAGES]
    for n in (args.only or []) + (args.skip or []) + ([args.start] if args.start else []):
        if n not in names:
            sys.exit(f"Unknown stage '{n}'. Use --list to see valid names.")
    chosen = list(STAGES)
    if args.group:
        chosen = [s for s in chosen if s[1] == args.group]
        if not chosen:
            groups = sorted({s[1] for s in STAGES})
            sys.exit(f"Unknown group '{args.group}'. Valid groups: {', '.join(groups)}")
    if args.only:
        chosen = [s for s in chosen if s[0] in args.only]
    if args.start:
        idx = names.index(args.start)
        chosen = [s for s in chosen if names.index(s[0]) >= idx]
    if args.skip:
        chosen = [s for s in chosen if s[0] not in args.skip]
    if not (args.group or args.only or args.include_search):
        chosen = [s for s in chosen if s[1] not in OPTIONAL_GROUPS]
    return chosen


def main() -> int:
    p = argparse.ArgumentParser(description="Run the FlowCast pipeline end to end.")
    p.add_argument("--list", action="store_true", help="list stages and exit")
    p.add_argument("--dry-run", action="store_true", help="print commands without running")
    p.add_argument("--only", nargs="+", metavar="STAGE", help="run only these stages")
    p.add_argument("--from", dest="start", metavar="STAGE", help="start at this stage")
    p.add_argument("--group", help="run one group of stages")
    p.add_argument("--skip", nargs="+", metavar="STAGE", help="skip these stages")
    p.add_argument("--include-search", action="store_true",
                   help="also run the optional GRU hyperparameter search (~3 h)")
    p.add_argument("--keep-going", action="store_true", help="continue after a failed stage")
    args = p.parse_args()

    if args.list:
        print(f"{'stage':<16}{'group':<13}command")
        for name, group, script, extra in STAGES:
            note = "   (optional)" if group in OPTIONAL_GROUPS else ""
            print(f"{name:<16}{group:<13}{script} {' '.join(extra)}{note}".rstrip())
        return 0

    stages = select(args)
    missing = [s[2] for s in stages if not (ROOT / s[2]).exists()]
    if missing:
        print("These scripts were not found (run from the repo root):")
        for m in missing:
            print("  ", m)
        return 2

    if args.dry_run:
        for name, _, script, extra in stages:
            print(f"[dry-run] {name}: {' '.join(cmd_for(script, extra))}")
        return 0

    LOG.parent.mkdir(parents=True, exist_ok=True)
    results: list[tuple[str, str, float]] = []
    t_all = time.time()
    with LOG.open("a", encoding="utf-8") as log:
        log.write(f"\n{'=' * 78}\nRun started {datetime.now():%Y-%m-%d %H:%M:%S}  python={sys.executable}\n")
        for i, (name, _, script, extra) in enumerate(stages, 1):
            print(f"[{i}/{len(stages)}] {name} ...", flush=True)
            log.write(f"\n--- {name}: {script} {' '.join(extra)}\n")
            log.flush()
            t0 = time.time()
            proc = subprocess.run(
                cmd_for(script, extra), cwd=ROOT, env=CHILD_ENV,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace",
            )
            dt = time.time() - t0
            log.write(proc.stdout)
            status = "ok" if proc.returncode == 0 else f"FAILED (exit {proc.returncode})"
            log.write(f"--- {name}: {status} in {dt:.1f}s\n")
            log.flush()
            results.append((name, status, dt))
            print(f"      {status} in {dt:.1f}s", flush=True)
            if proc.returncode != 0:
                print("\n".join(proc.stdout.strip().splitlines()[-15:]))
                if not args.keep_going:
                    print(f"\nStopped at '{name}'. Fix it, then resume with: "
                          f"python run_pipeline.py --from {name}")
                    break

    print("\nSummary")
    for name, status, dt in results:
        print(f"  {name:<16}{status:<22}{dt:>8.1f}s")
    print(f"  total {time.time() - t_all:.1f}s   log: {LOG.relative_to(ROOT)}")
    return 0 if all(r[1] == "ok" for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())