"""M6 step 5 - does a better volume forecast lift congestion macro-F1?  (PRD target 0.80)

M5 showed that congestion is volume/capacity banded (oracle macro-F1 0.9934) and that
forecast error is what holds the classifiers at ~0.75. Here each saved GRU seed forecasts
next-window volume on the test rows; the forecast is banded with the same V/C rule
(V/C = volume / (0.5 x road_capacity); <0.5 Free-flow, <0.8 Moderate, <1.0 Heavy, else
Severe) and scored against the true target_congestion_next.

Reproducibility guards: the rebuilt windows must match the training-time scaler, and the
volume RMSE printed here must equal the RMSE logged when each seed was trained.

    python src/dl_congestion_band.py [--prefix gru_h64_l1_n48_d0.1]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

import dl_model as dm
import ml_models as m
import sequences as sq

ORDER = ["Free-flow", "Moderate", "Heavy", "Severe"]


def band(vc: np.ndarray) -> np.ndarray:
    return np.select([vc < 0.5, vc < 0.8, vc < 1.0], ORDER[:3], default="Severe")


def score(y_cls: np.ndarray, vol: np.ndarray, cap: np.ndarray, mask=None) -> dict:
    pred = band(vol / cap)
    if mask is not None:
        y_cls, pred = y_cls[mask], pred[mask]
    return {"macro_f1": f1_score(y_cls, pred, labels=ORDER, average="macro", zero_division=0),
            "accuracy": accuracy_score(y_cls, pred),
            "per_class": f1_score(y_cls, pred, labels=ORDER, average=None, zero_division=0).tolist()}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--prefix", default="gru_h64_l1_n48_d0.1")
    p.add_argument("--path", default=sq.PARQUET)
    args = p.parse_args()

    files = sorted(Path("models").glob(f"dl_volume_{args.prefix}_s*.pt"))
    if not files:
        raise SystemExit(f"no checkpoints models/dl_volume_{args.prefix}_s*.pt")
    ck0 = torch.load(files[0], weights_only=False)
    data, df, _ = sq.build_sequence_data(ck0["config"]["seq_len"], path=args.path)
    te = data.splits["test"]

    keys = pd.DataFrame({"road_id": data.roads[te.road],
                         "timestamp": pd.to_datetime(te.ts).astype(df["timestamp"].dtype)})
    lab = df[["road_id", "timestamp", "road_capacity", "target_congestion_next"]]
    mg = keys.merge(lab, on=["road_id", "timestamp"], how="left", validate="one_to_one")
    assert len(mg) == len(te) and mg["target_congestion_next"].notna().all()
    cap = 0.5 * mg["road_capacity"].to_numpy(float)
    y_cls = mg["target_congestion_next"].astype(str).to_numpy()
    ok = te.next_ok

    print(f"\nTest rows: {len(te)}  (30-min-horizon rows: {int(ok.sum())})")
    oracle = score(y_cls, te.y, cap)
    print(f"Oracle (band the TRUE next volume): macro-F1 {oracle['macro_f1']:.4f}  "
          f"accuracy {oracle['accuracy']:.4f}   [M5: 0.9934]")

    rows, preds = [], []
    for f in files:
        ck = torch.load(f, weights_only=False)
        cfg = ck["config"]
        assert ck["names"] == data.names and abs(ck["y_mean"] - data.y_mean) < 1e-6, \
            "rebuilt data differs from training-time data"
        model = dm.SeqRegressor(len(ck["names"]), len(ck["roads"]), cfg["hidden"],
                                cfg["layers"], cfg["dropout"], cfg["cell"])
        model.load_state_dict(ck["state_dict"])
        vol = dm.predict(model, data, te)
        preds.append(vol)
        rmse = float(np.sqrt(np.mean((te.y - vol) ** 2)))
        s_all, s_ok = score(y_cls, vol, cap), score(y_cls, vol, cap, ok)
        rows.append({"seed": cfg["seed"], "volume_rmse": rmse, "macro_f1": s_all["macro_f1"],
                     "accuracy": s_all["accuracy"], "macro_f1_30min": s_ok["macro_f1"]})
        print(f"  seed {cfg['seed']}: volume RMSE {rmse:.2f}  macro-F1 {s_all['macro_f1']:.4f}  "
              f"accuracy {s_all['accuracy']:.4f}  (30-min rows: {s_ok['macro_f1']:.4f})")

    t = pd.DataFrame(rows)
    print("\nAcross seeds (mean +/- std):")
    for c in ("volume_rmse", "macro_f1", "accuracy", "macro_f1_30min"):
        print(f"  {c:<16}{t[c].mean():8.4f} +/- {t[c].std(ddof=1) if len(t) > 1 else float('nan'):.4f}")

    ens = np.mean(preds, axis=0)
    e_all = score(y_cls, ens, cap)
    print(f"\n{len(preds)}-seed average forecast (exploratory, not a single model): "
          f"volume RMSE {np.sqrt(np.mean((te.y - ens) ** 2)):.2f}  macro-F1 {e_all['macro_f1']:.4f}")
    best = score(y_cls, preds[0], cap)
    print("Per-class F1 of the first seed (Free-flow, Moderate, Heavy, Severe): "
          + ", ".join(f"{v:.3f}" for v in best["per_class"]))

    print("\nReference (test): M5 forecast-then-band XGBoost 0.7568 | M5 selected Random Forest "
          "classifier 0.7520 | PRD target 0.80 | oracle 0.9934")
    Path("reports").mkdir(exist_ok=True)
    Path("reports/dl_congestion_band.json").write_text(json.dumps(
        {"oracle": oracle, "seeds": rows, "ensemble_macro_f1": e_all["macro_f1"]}, indent=2,
        default=float))


if __name__ == "__main__":
    main()