"""M7 step 1 - the dashboard's prediction table, with a confidence on every forecast.

The Streamlit app (dashboard/app.py) only READS files; it never loads a model or retrains
(PRD 14). This script is the one place that runs the saved models and writes what the app shows.

What it writes to data/dashboard/
  predictions_test.parquet   one row per M5 test row (26,502): road, time, the actual next-window
                             values, every model's prediction, and its confidence
  coverage.csv               do the intervals cover what they claim? overall and per road (test)
  meta.json                  model versions, row counts, alpha, build time

Models used (all exported earlier, none retrained here):
  volume       GRU (models/volume_gru_model.pt)   and XGBoost (models/volume_model.joblib)
  travel time  XGBoost  (models/travel_time_model.joblib)
  congestion   Random Forest (models/congestion_model.joblib) -> class + class probabilities
  accident     XGBoost classifier (models/accident_model.joblib) -> risk probability

Confidence (FR-11), chosen with the user:
  * volume and travel time: split-conformal prediction interval. Residuals |actual - prediction|
    are taken on the VALIDATION rows (never test), per road, and the finite-sample quantile
    ceil((n + 1)(1 - alpha)) / n of them is the half-width: interval = prediction +/- that.
    Lower bounds are clipped at 0.  The coverage guarantee needs exchangeable data; a time
    series is only approximately so, so coverage is MEASURED on test (coverage.csv), not assumed.
  * congestion: the Random Forest's class probabilities (and the top-class probability).
  * accident: the model's risk probability; the model is weak (ROC-AUC about 0.63), so this is
    a low-confidence risk score, not a calibrated probability.

Usage (from flowcast/):
    python src/build_dashboard_data.py [--alpha 0.1]
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, roc_auc_score

import dl_model as dm
import conformal as cf
import ml_models as m
import sequences as sq

OUT = Path("data/dashboard")
MODELS = Path("models")
KEYS = ["road_id", "timestamp"]
TARGETS = ["target_volume_next", "target_travel_time_next",
           "target_congestion_next", "target_accident_next"]
# the figures reported in the model write-ups: a rebuild that disagrees is flagged
EXPECT = {"gru_rmse": (56.70, 0.02), "xgb_mape": (9.98, 0.05), "tt_rmse": (1.09, 0.02),
          "cong_f1": (0.7520, 0.003), "acc_auc": (0.6288, 0.005)}


# ------------------------------------------------------------------ data
def load_frames(path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """M5's validation and test rows (same construction as sequences.py), plus the time the
    forecast is for (the next RECORDED window, which is 30 min ahead except around gaps)."""
    df = pd.read_parquet(path)
    df = m.add_forecast_targets(df)
    df["target_timestamp"] = (df.sort_values(KEYS).groupby("road_id")["timestamp"].shift(-1))
    has = df[TARGETS[0]].notna()
    for t in TARGETS[1:]:
        assert (df[t].notna() == has).all(), f"{t} has different missing rows from volume"
    _, val, test = m.time_based_split(df[has])
    return val.reset_index(drop=True), test.reset_index(drop=True)


def _scaled(bundle: dict, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    X = frame[bundle["feature_cols"]]
    kept = X.notna().all(axis=1).to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bundle["scaler"].transform(X[kept]), kept


def classical_regression(task: str, frame: pd.DataFrame) -> np.ndarray:
    b = joblib.load(MODELS / f"{task}_model.joblib")
    Xs, kept = _scaled(b, frame)
    out = np.full(len(frame), np.nan)
    out[kept] = b["model"].predict(Xs)
    return out


def gru_predictions(path: str) -> tuple[dict[str, pd.DataFrame], dict]:
    ck = torch.load(MODELS / "volume_gru_model.pt", weights_only=False)
    data, _, _ = sq.build_sequence_data(ck["seq_len"], path=path)
    assert ck["names"] == data.names and abs(ck["y_mean"] - data.y_mean) < 1e-6, \
        "rebuilt windows differ from the exported model's training data"
    c = ck["config"]
    model = dm.SeqRegressor(len(ck["names"]), len(ck["roads"]), c["hidden"], c["layers"],
                            c["dropout"], c["cell"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    out = {}
    for name in ("val", "test"):
        s = data.splits[name]
        out[name] = pd.DataFrame({"road_id": data.roads[s.road],
                                  "timestamp": pd.to_datetime(s.ts),
                                  "pred_volume_gru": dm.predict(model, data, s)})
    return out, {"run_tag": ck.get("run_tag"), "seq_len": ck["seq_len"], "config": c}


def predict_all(frame: pd.DataFrame, gru: pd.DataFrame, split: str) -> pd.DataFrame:
    """Every model's prediction for every row of `frame`, plus the actual next-window values."""
    out = frame[["road_id", "road_name", "timestamp", "target_timestamp", "traffic_volume",
                 "avg_speed", "road_capacity"]].copy()
    out["horizon_min"] = (out["target_timestamp"] - out["timestamp"]).dt.total_seconds() / 60
    out["next_ok"] = out["horizon_min"] == 30
    out["y_volume"] = frame["target_volume_next"].to_numpy()
    out["y_travel_time"] = frame["target_travel_time_next"].to_numpy()
    out["y_congestion"] = frame["target_congestion_next"].astype(str).to_numpy()
    out["y_accident"] = frame["target_accident_next"].astype(int).to_numpy()

    gru = gru.assign(timestamp=gru["timestamp"].astype(frame["timestamp"].dtype))
    out = out.merge(gru, on=KEYS, how="left", validate="one_to_one")
    miss = int(out["pred_volume_gru"].isna().sum())
    assert split != "test" or miss == 0, f"{miss} test rows have no GRU window"
    if miss:
        print(f"  note: {miss} {split} rows have no complete GRU window (left empty)")

    out["pred_volume_xgb"] = classical_regression("volume", frame)
    out["pred_travel_time"] = classical_regression("travel_time", frame)

    bc = joblib.load(MODELS / "congestion_model.joblib")
    Xs, kept = _scaled(bc, frame)
    classes = [str(c) for c in bc["model"].classes_]
    proba = np.full((len(frame), len(classes)), np.nan)
    proba[kept] = bc["model"].predict_proba(Xs)
    for j, c in enumerate(classes):
        out[f"p_{c}"] = proba[:, j]
    ok = kept
    out["pred_congestion"] = None
    out.loc[ok, "pred_congestion"] = np.asarray(classes)[proba[ok].argmax(1)]
    out["conf_congestion"] = np.nanmax(proba, axis=1)

    ba = joblib.load(MODELS / "accident_model.joblib")
    Xa, kept_a = _scaled(ba, frame)
    risk = np.full(len(frame), np.nan)
    risk[kept_a] = ba["model"].predict_proba(Xa)[:, 1]
    out["accident_risk"] = risk
    out["accident_flag"] = out["accident_risk"] >= ba["threshold"]
    out.attrs["accident_threshold"] = float(ba["threshold"])
    out.attrs["classes"] = classes
    return out


# ------------------------------------------------------------------ confidence
def conformal_halfwidths(road: np.ndarray, abs_resid: np.ndarray, alpha: float) -> dict:
    """Per-road split-conformal half-width: the ceil((n+1)(1-alpha))/n quantile of |residual|.
    With too few residuals for the target level the largest residual is used."""
    q = {}
    for r in np.unique(road):
        v = np.sort(abs_resid[road == r])
        n = len(v)
        k = min(n, math.ceil((n + 1) * (1 - alpha)))
        q[r] = float(v[k - 1])
    return q


def add_interval(test: pd.DataFrame, val: pd.DataFrame, pred_col: str, y_col: str,
                 alpha: float) -> pd.DataFrame:
    v = val.dropna(subset=[pred_col])
    q = conformal_halfwidths(v["road_id"].to_numpy(), (v[y_col] - v[pred_col]).abs().to_numpy(), alpha)
    half = test["road_id"].map(q)
    assert half.notna().all(), f"{pred_col}: a test road has no validation residuals"
    test[f"{pred_col}_lo"] = (test[pred_col] - half).clip(lower=0)
    test[f"{pred_col}_hi"] = test[pred_col] + half
    return test


def coverage_table(test: pd.DataFrame, cols: list[tuple[str, str]], alpha: float) -> pd.DataFrame:
    rows = []
    for pred, y in cols:
        inside = (test[y] >= test[f"{pred}_lo"]) & (test[y] <= test[f"{pred}_hi"])
        width = test[f"{pred}_hi"] - test[f"{pred}_lo"]
        rows.append({"quantity": pred, "scope": "all", "n": len(test), "nominal": 1 - alpha,
                     "empirical": float(inside.mean()), "mean_width": float(width.mean())})
        for r, g in test.groupby("road_id"):
            rows.append({"quantity": pred, "scope": r, "n": len(g), "nominal": 1 - alpha,
                         "empirical": float(inside[g.index].mean()),
                         "mean_width": float(width[g.index].mean())})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ main
def check(name: str, value: float) -> None:
    want, tol = EXPECT[name]
    flag = "OK" if abs(value - want) <= tol else "MISMATCH - differs from the reported figure!"
    print(f"  reproduces report? {name} = {value:.4f} (reported about {want}) -> {flag}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--path", default=sq.PARQUET)
    p.add_argument("--alpha", type=float, default=0.1, help="1 - nominal interval coverage")
    args = p.parse_args()

    val_f, test_f = load_frames(args.path)
    print(f"validation rows {len(val_f):,}   test rows {len(test_f):,}")
    assert len(test_f) == 26502, f"expected M5's 26,502 test rows, got {len(test_f)}"

    gru, gru_info = gru_predictions(args.path)
    val = predict_all(val_f, gru["val"], "val")
    test = predict_all(test_f, gru["test"], "test")
    assert test[["pred_volume_xgb", "pred_travel_time", "pred_congestion",
                 "accident_risk"]].notna().all().all(), "a test row has no classical prediction"

    print("\nReproducing the reported test figures from the saved models:")
    r = m.regression_metrics(test["y_volume"], test["pred_volume_gru"], "GRU volume")
    check("gru_rmse", r["rmse"])
    r = m.regression_metrics(test["y_volume"], test["pred_volume_xgb"], "XGBoost volume")
    check("xgb_mape", r["mape"])
    r = m.regression_metrics(test["y_travel_time"], test["pred_travel_time"], "travel time")
    check("tt_rmse", r["rmse"])
    f1 = f1_score(test["y_congestion"], test["pred_congestion"],
                  labels=test.attrs["classes"], average="macro", zero_division=0)
    check("cong_f1", float(f1))
    check("acc_auc", float(roc_auc_score(test["y_accident"], test["accident_risk"])))

    pairs = [("pred_volume_gru", "y_volume"), ("pred_volume_xgb", "y_volume"),
             ("pred_travel_time", "y_travel_time")]
    chosen, sel_parts = {}, []
    for pred, y in pairs:
        chosen[pred], tbl = cf.select(val, pred, y, args.alpha)      # pre-declared rule, validation only
        sel_parts.append(tbl)
        test = cf.apply(test, val, pred, y, args.alpha, chosen[pred])
    sel = pd.concat(sel_parts, ignore_index=True)
    print("\nInterval method chosen on a time-split of VALIDATION (rule in src/conformal.py):")
    for pred, _ in pairs:
        t = sel[sel["quantity"] == pred]
        print(f"  {pred:<18} -> {chosen[pred]}")
        for _, r in t.iterrows():
            print(f"      {r['method']:<12} overall {r['overall']:.3f}  worst-band deviation {r['worst_dev']:.3f}"
                  f"  width {r['mean_width']:.1f}  {'qualifies' if r['qualifies'] else 'rejected (overall coverage)'}"
                  f"{'  <- chosen' if r['chosen'] else ''}")
    cov = coverage_table(test, pairs, args.alpha)
    lvl = cf.level_table(test, pairs, chosen, args.alpha)
    print("\nTEST coverage by predicted level (quintile bands; nominal %.0f%%):" % (100 * (1 - args.alpha)))
    for pred, _ in pairs:
        g = lvl[lvl["quantity"] == pred]
        print(f"  {pred:<18} " + "  ".join(f"{c:.3f}" for c in g["coverage"]))

    print(f"\nInterval coverage on TEST (nominal {1 - args.alpha:.0%}, calibrated on validation only):")
    for _, row in cov[cov["scope"] == "all"].iterrows():
        print(f"  {row['quantity']:<18} empirical {row['empirical']:.3f}   mean width {row['mean_width']:.2f}")
    roads = cov[cov["scope"] != "all"]
    for q_, g in roads.groupby("quantity"):
        print(f"  {q_:<18} per-road coverage range {g['empirical'].min():.3f} - {g['empirical'].max():.3f}")

    OUT.mkdir(parents=True, exist_ok=True)
    test.to_parquet(OUT / "predictions_test.parquet", index=False)
    cov.to_csv(OUT / "coverage.csv", index=False)
    lvl.to_csv(OUT / "coverage_by_level.csv", index=False)
    Path("reports").mkdir(exist_ok=True)
    sel.to_csv("reports/conformal_selection.csv", index=False)
    meta = {"built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "alpha": args.alpha, "interval_methods": chosen, "val_rows": len(val), "test_rows": len(test),
            "gru": gru_info, "congestion_classes": test.attrs.get("classes"),
            "accident_threshold": test.attrs.get("accident_threshold"),
            "python": platform.python_version(), "torch": torch.__version__,
            "pandas": pd.__version__}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    size = (OUT / "predictions_test.parquet").stat().st_size / 1e6
    print(f"\nSaved {OUT / 'predictions_test.parquet'} ({size:.1f} MB, {test.shape[1]} columns), "
          f"{OUT / 'coverage.csv'}, {OUT / 'meta.json'}")


if __name__ == "__main__":
    main()