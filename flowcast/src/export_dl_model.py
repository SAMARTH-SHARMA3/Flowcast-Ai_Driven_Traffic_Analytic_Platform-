"""M6 - export the deployable sequence model (FR-12) and write its model card.

Model = the seed run with the LOWEST VALIDATION RMSE among the final-config seed runs
(never chosen on test). The script
  1. rebuilds the windows and checks they match the training-time scaler,
  2. reproduces the logged test RMSE from the saved checkpoint,
  3. writes models/volume_gru_model.pt (weights, config, channel names, scaling, road
     order, library versions) and reloads it, asserting identical predictions,
  4. writes models/volume_gru_model_card.md, generated from the saved result files so the
     numbers in the card cannot drift from the runs.

    python src/export_dl_model.py
"""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import dl_model as dm
import dl_search as ds
import dl_seeds as dsd
import sequences as sq

OUT_PT = Path("models/volume_gru_model.pt")
OUT_CARD = Path("models/volume_gru_model_card.md")
XGB = {"rmse": 61.99, "mae": 41.81, "mape": 9.98, "r2": 0.9537}


def build_model(ck: dict) -> torch.nn.Module:
    c = ck["config"]
    model = dm.SeqRegressor(len(ck["names"]), len(ck["roads"]), c["hidden"], c["layers"],
                            c["dropout"], c["cell"])
    model.load_state_dict(ck["state_dict"])
    return model.eval()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=sq.PARQUET)
    args = ap.parse_args()
    base = ds.best_config(ds.load_runs())
    seeds = pd.read_csv(ds.REPORTS / "dl_seed_results.csv").sort_values("val_rmse")
    seed = int(seeds.iloc[0]["seed"])
    tag = dsd.seed_tag(base, seed)
    run = json.loads((ds.REPORTS / f"dl_run_{tag}.json").read_text())
    ck = torch.load(f"models/dl_volume_{tag}.pt", weights_only=False)
    cfg = ck["config"]
    print(f"Exporting {tag}  (lowest validation RMSE of {len(seeds)} seeds: "
          f"{seeds.iloc[0]['val_rmse']:.3f})")

    data, _, _ = sq.build_sequence_data(cfg["seq_len"], path=args.path)
    assert ck["names"] == data.names and abs(ck["y_mean"] - data.y_mean) < 1e-6, \
        "rebuilt data differs from training-time data"
    te = data.splits["test"]
    pred = dm.predict(build_model(ck), data, te)
    rmse = float(np.sqrt(np.mean((te.y - pred) ** 2)))
    logged = run["test"]["all"]["rmse"]
    assert abs(rmse - logged) < 0.01, f"test RMSE {rmse:.3f} != logged {logged:.3f}"
    print(f"Test RMSE reproduced from checkpoint: {rmse:.2f} (logged {logged:.2f})")

    bundle = {k: ck[k] for k in ("state_dict", "config", "names", "scale", "y_mean", "y_std", "roads")}
    bundle["seq_len"] = cfg["seq_len"]
    bundle["run_tag"] = tag
    bundle["versions"] = {"python": platform.python_version(), "torch": torch.__version__,
                          "numpy": np.__version__, "pandas": pd.__version__}
    OUT_PT.parent.mkdir(exist_ok=True)
    torch.save(bundle, OUT_PT)

    ck2 = torch.load(OUT_PT, weights_only=False)
    pred2 = dm.predict(build_model(ck2), data, te)
    assert np.array_equal(pred, pred2), "reloaded model predicts differently"
    print(f"Saved {OUT_PT} ({OUT_PT.stat().st_size / 1e3:.0f} KB); reload reproduces predictions exactly")

    write_card(bundle, run, seeds, data)
    print(f"Saved {OUT_CARD}")


def write_card(b: dict, run: dict, seeds: pd.DataFrame, data: sq.SequenceData) -> None:
    c, v, t = b["config"], run["val"]["all"], run["test"]["all"]
    t30 = run["test"]["next_ok"]
    n_par = sum(p.numel() for p in build_model(b).parameters())
    f = lambda col: f"{seeds[col].mean():.2f} +/- {seeds[col].std(ddof=1):.2f}"
    band = ""
    bp = ds.REPORTS / "dl_congestion_band.json"
    if bp.exists():
        s = pd.DataFrame(json.loads(bp.read_text())["seeds"])
        band = (f"\n## Congestion from this model's forecast\nBanding the next-window volume "
                f"forecast with V/C = volume / (0.5 x road_capacity) (<0.5 Free-flow, <0.8 "
                f"Moderate, <1.0 Heavy, else Severe) gives test macro-F1 "
                f"**{s['macro_f1'].mean():.4f} +/- {s['macro_f1'].std(ddof=1):.4f}** over "
                f"{len(s)} seeds (PRD target 0.80 not met; M5 Random Forest classifier 0.7520).\n")
    n_rmse = int((seeds["test_rmse"] < XGB["rmse"]).sum())
    n_mape = int((seeds["test_mape"] < XGB["mape"]).sum())
    beat_txt = (f"{n_rmse} of {len(seeds)} seeds beat XGBoost on test RMSE and {n_mape} of "
                f"{len(seeds)} on test MAPE")
    chans = ", ".join(f"`{n}`" for n in b["names"])
    OUT_CARD.write_text(f"""# Model card - volume sequence forecaster (GRU)

**File:** `models/volume_gru_model.pt` | **Run:** `{b['run_tag']}` | **PRD:** FR-09, FR-12, section 12

## What it predicts
Next 30-minute-window traffic volume (vehicles per window) for one road segment, from the
previous {b['seq_len']} windows ({b['seq_len'] * 0.5:g} h) of that segment. Randomly initialised, trained from
scratch (no pre-trained weights).

## Architecture and training
GRU, hidden {c['hidden']}, {c['layers']} layer(s), dropout {c['dropout']} before the dense head,
8-dim road embedding concatenated to the last hidden state, dense head -> volume.
{n_par:,} parameters. MSE on z-scored volume, Adam (lr {c['lr']}, ReduceLROnPlateau x0.5,
patience 2), batch {c['batch']}, gradient clipping 1.0, early stopping on validation loss
(patience {c['patience']}, best weights restored; best epoch {run['best_epoch']}), seed {c['seed']}.

## Data and windowing
* Chronological split as in M5: train rows to 2025-04-16 15:30, validation 2025-04-16 16:00 to
  2025-05-09 07:00, test 2025-05-09 07:30 to 2025-05-31 23:00 (26,502 test rows, identical to M5).
* Each road is placed on the full 30-min grid. A missing sensor window is carried forward from
  the last real reading and flagged by the `observed` channel (about 2.5% of windows are missing;
  about 70% of 48-step windows contain at least one).
* Scaling fitted on training rows only: min-max for bounded columns (occupancy, visibility,
  pct_*), z-score for other continuous columns, binary and sin/cos columns unscaled.
  Target z-scored; predictions are un-scaled with `y_mean`, `y_std`.
* Per-step channels ({len(b['names'])}): {chans}.
  Lag and rolling columns are not used; v_c_ratio, capacity_headroom and vehicle_count are
  excluded, as in M5, to avoid near-duplicates of current volume.

## Performance (volume, test set)
| Model | RMSE | MAE | MAPE | R2 |
|---|---|---|---|---|
| **This model (seed {c['seed']})** | {t['rmse']:.2f} | {t['mae']:.2f} | {t['mape']:.2f}% | {t['r2']:.4f} |
| Same config, {len(seeds)} seeds (mean +/- std) | {f('test_rmse')} | {f('test_mae')} | {f('test_mape')}% | {seeds['test_r2'].mean():.3f} |
| XGBoost (M5 best classical) | {XGB['rmse']} | {XGB['mae']} | {XGB['mape']}% | {XGB['r2']} |

Validation (seed {c['seed']}): RMSE {v['rmse']:.2f}, MAPE {v['mape']:.2f}%. On the rows whose target is
exactly 30 minutes ahead (97.4% of test): RMSE {t30['rmse']:.2f}. {beat_txt} (PRD 3.3).
{band}
## Intended use
Near-term (30-minute-ahead) volume forecast per segment for the dashboard.

## Limitations
* One chronological test window of about three weeks, January-May 2025, 25 segments; seasonal
  and out-of-corridor performance is untested.
* The deployed seed was chosen on validation among {len(seeds)} seeds; the five-seed mean is the
  fair estimate of expected error.
* About 2.6% of M5-style targets are 60-90 min ahead (missing next window); error on those rows
  is higher. At gap steps the sin/cos time encodings are carried forward, not recomputed.
* No uncertainty estimate (PRD FR-11, Should) is produced.
* Needs 48 steps of history per segment; inputs must be built with the same scaling, channel
  order and gap rule as `src/sequences.py`.

## Loading
```python
import torch, sys; sys.path.insert(0, "src")
import dl_model as dm
ck = torch.load("models/volume_gru_model.pt", weights_only=False)
c = ck["config"]
model = dm.SeqRegressor(len(ck["names"]), len(ck["roads"]), c["hidden"], c["layers"], c["dropout"], c["cell"])
model.load_state_dict(ck["state_dict"]); model.eval()
# x: (batch, {b['seq_len']}, {len(b['names'])}) float32 scaled windows; road: (batch,) int index into ck["roads"]
# volume = model(x, road).detach().numpy() * ck["y_std"] + ck["y_mean"]
```
Built with: {', '.join(f'{k} {val}' for k, val in b['versions'].items())}.
""", encoding="utf-8")


if __name__ == "__main__":
    main()