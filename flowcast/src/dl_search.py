"""M6 step 3 - staged hyperparameter search for the GRU/LSTM, on VALIDATION only.

Each stage varies a few settings around the best configuration found so far
(lowest validation RMSE). Search runs use --no-test, so the test slice is never
scored during tuning. Finished runs (reports/dl_run_<tag>.json) are skipped,
so an interrupted search resumes where it stopped.

    python src/dl_search.py --dry-run          # show what would run
    python src/dl_search.py                    # all three stages (~3 h)
    python src/dl_search.py --stage 1          # one stage
    python src/dl_search.py --summary          # table of every run so far
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPORTS = Path("reports")
DEFAULT = dict(cell="gru", seq_len=48, hidden=64, layers=1, dropout=0.2, lr=1e-3, batch=256)
KEYS = list(DEFAULT)


def tag_of(c: dict) -> str:
    t = f"{c['cell']}_h{c['hidden']}_l{c['layers']}_n{c['seq_len']}"
    if c["dropout"] != 0.2: t += f"_d{c['dropout']}"
    if c["lr"] != 1e-3:     t += f"_lr{c['lr']}"
    if c["batch"] != 256:   t += f"_b{c['batch']}"
    return t


def load_runs() -> pd.DataFrame:
    rows = []
    for f in sorted(REPORTS.glob("dl_run_*.json")):
        j = json.loads(f.read_text())
        cfg = j["config"]
        if "smoke" in f.name or re.search(r"_s\d+$", f.stem):
            continue                                  # skip smoke tests and seed-repeat runs
        rows.append({**{k: cfg[k] for k in KEYS}, "tag": f.stem[len("dl_run_"):],
                     "best_epoch": j["best_epoch"],
                     "val_rmse": j["val"]["all"]["rmse"], "val_mape": j["val"]["all"]["mape"]})
    return pd.DataFrame(rows)


def best_config(runs: pd.DataFrame) -> dict:
    if runs.empty:
        return dict(DEFAULT)
    r = runs.sort_values("val_rmse").iloc[0]
    return {k: (r[k].item() if hasattr(r[k], "item") else r[k]) for k in KEYS}


def stage_configs(stage: int, base: dict) -> list[dict]:
    def v(**kw): return {**base, **kw}
    if stage == 1:
        return [v(seq_len=n) for n in (12, 24, 96)]
    if stage == 2:
        return [v(hidden=h, layers=l) for h, l in ((32, 1), (128, 1), (64, 2), (128, 2))]
    return ([v(dropout=d) for d in (0.1, 0.3)] + [v(lr=x) for x in (3e-4, 3e-3)]
            + [v(batch=b) for b in (128, 512)])


def run_one(c: dict, args) -> None:
    cmd = [sys.executable, "src/dl_model.py", "--no-test", "--tag", tag_of(c),
           "--cell", c["cell"], "--seq-len", str(c["seq_len"]), "--hidden", str(c["hidden"]),
           "--layers", str(c["layers"]), "--dropout", str(c["dropout"]), "--lr", str(c["lr"]),
           "--batch", str(c["batch"]), "--epochs", str(args.epochs), "--patience", str(args.patience)]
    if args.path:
        cmd += ["--path", args.path]
    print(f"\n>>> {tag_of(c)}", flush=True)
    if subprocess.run(cmd).returncode != 0:
        raise SystemExit(f"run {tag_of(c)} failed - search stopped (rerun to resume)")


def summary() -> None:
    runs = load_runs()
    if runs.empty:
        print("no runs yet"); return
    runs = runs.sort_values("val_rmse")
    REPORTS.mkdir(exist_ok=True)
    runs.to_csv(REPORTS / "dl_search_log.csv", index=False)
    print(f"\n{len(runs)} configurations scored on validation (reports/dl_search_log.csv):")
    print(runs[["tag", "best_epoch", "val_rmse", "val_mape"]].to_string(index=False))
    print(f"\nBest on validation: {runs.iloc[0]['tag']}  (val RMSE {runs.iloc[0]['val_rmse']:.2f})")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["1", "2", "3", "all"], default="all")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--path", default="")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--summary", action="store_true")
    args = p.parse_args()
    if args.summary:
        summary(); return
    for stage in ([1, 2, 3] if args.stage == "all" else [int(args.stage)]):
        base = best_config(load_runs())
        todo = [c for c in stage_configs(stage, base) if not (REPORTS / f"dl_run_{tag_of(c)}.json").exists()]
        print(f"\nStage {stage}: base = {tag_of(base)}; {len(todo)} run(s) to do")
        for c in todo:
            if args.dry_run:
                print("  would run", tag_of(c))
            else:
                run_one(c, args)
    if not args.dry_run:
        summary()


if __name__ == "__main__":
    main()