"""M6 step 4 - repeat the validation-selected GRU/LSTM config over several seeds.

Why: one training run is one draw. Five seeds give mean +/- std of validation and
TEST error, so the comparison with XGBoost (test RMSE 61.99, MAPE 9.98%) comes with a
noise estimate. The configuration is NOT chosen here: it is the lowest-validation-RMSE
run in reports/dl_run_*.json (seed runs excluded). Each run scores the test slice once.

    python src/dl_seeds.py --dry-run
    python src/dl_seeds.py                       # seeds 42-46, ~1.5-2 h
    python src/dl_seeds.py --summary             # table from finished runs
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import dl_search as ds

XGB_TEST_RMSE, XGB_TEST_MAPE = 61.99, 9.98


def seed_tag(base: dict, seed: int) -> str:
    return f"{ds.tag_of(base)}_s{seed}"


def summarize(base: dict, seeds: list[int]) -> None:
    rows = []
    for sd in seeds:
        f = ds.REPORTS / f"dl_run_{seed_tag(base, sd)}.json"
        if not f.exists():
            continue
        j = json.loads(f.read_text())
        rows.append({"seed": sd, "best_epoch": j["best_epoch"],
                     "val_rmse": j["val"]["all"]["rmse"], "val_mape": j["val"]["all"]["mape"],
                     "test_rmse": j["test"]["all"]["rmse"], "test_mae": j["test"]["all"]["mae"],
                     "test_mape": j["test"]["all"]["mape"], "test_r2": j["test"]["all"]["r2"],
                     "test_rmse_30min": j["test"]["next_ok"]["rmse"]})
    if not rows:
        print("no finished seed runs yet"); return
    df = pd.DataFrame(rows)
    df.to_csv(ds.REPORTS / "dl_seed_results.csv", index=False)
    print(f"\nConfig: {ds.tag_of(base)}   ({len(df)} seeds)")
    print(df.round(3).to_string(index=False))
    print("\n              mean      std      min      max")
    for c in ("val_rmse", "test_rmse", "test_mae", "test_mape", "test_r2", "test_rmse_30min"):
        v = df[c].to_numpy()
        print(f"{c:<16}{v.mean():>8.3f} {v.std(ddof=1) if len(v) > 1 else float('nan'):>8.3f} "
              f"{v.min():>8.3f} {v.max():>8.3f}")
    beat = int((df["test_rmse"] < XGB_TEST_RMSE).sum())
    print(f"\nXGBoost (M5): test RMSE {XGB_TEST_RMSE}, MAPE {XGB_TEST_MAPE}%")
    print(f"Seeds with test RMSE below XGBoost: {beat} of {len(df)}")
    print(f"Mean test RMSE vs XGBoost: {df['test_rmse'].mean():.2f} vs {XGB_TEST_RMSE} "
          f"({(1 - df['test_rmse'].mean() / XGB_TEST_RMSE):+.1%})")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--path", default="")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--summary", action="store_true")
    args = p.parse_args()

    base = ds.best_config(ds.load_runs())
    print(f"Selected on validation: {ds.tag_of(base)}")
    if not args.summary:
        for sd in args.seeds:
            tag = seed_tag(base, sd)
            if (ds.REPORTS / f"dl_run_{tag}.json").exists():
                print(f"  seed {sd}: done, skipping"); continue
            cmd = [sys.executable, "src/dl_model.py", "--tag", tag, "--seed", str(sd),
                   "--cell", base["cell"], "--seq-len", str(base["seq_len"]),
                   "--hidden", str(base["hidden"]), "--layers", str(base["layers"]),
                   "--dropout", str(base["dropout"]), "--lr", str(base["lr"]),
                   "--batch", str(base["batch"]), "--epochs", str(args.epochs),
                   "--patience", str(args.patience)]
            if args.path:
                cmd += ["--path", args.path]
            print(f"\n>>> seed {sd}  ({tag})", flush=True)
            if args.dry_run:
                print("   ", " ".join(cmd)); continue
            if subprocess.run(cmd).returncode != 0:
                raise SystemExit(f"seed {sd} failed - rerun to resume")
    summarize(base, args.seeds)


if __name__ == "__main__":
    main()