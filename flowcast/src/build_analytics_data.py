"""M7 step 2 - the analytics tables behind the dashboard's other six views.

Reads the cleaned feature table (all of Jan-May 2025), the prediction table written by
build_dashboard_data.py, the exported models and the M5/M6 result files, and writes small tables to
data/dashboard/. The app only reads these; every number it shows is an aggregate computed here.

  hourly_profile.parquet     road x weekday/weekend x hour: mean volume, speed, V/C       (Historical trends)
  daily_trend.parquet        road x date: mean volume and speed per 30-min window         (Historical trends)
  congestion_grid.parquet    road x 30-min window: observed congestion class 0-3          (Congestion heatmap)
  road_comparison.parquet    per road: volume, speed, V/C, congestion share, travel-time
                             reliability, and the GRU's test error                         (Road comparison)
  model_metrics.csv          test metrics of the deployed models, computed from the
                             prediction table                                              (Model performance)
  gru_seeds.csv, mt_seeds.csv  copies of the M6 five-seed result files                     (Model performance)
  feature_importance.parquet ranked importances of the tree ensembles                      (Feature importance)
  weather_summary.parquet    traffic by weather condition / rainfall / visibility band     (Weather vs traffic)
  weather_error.parquet      GRU forecast error by weather condition (test rows)           (Weather vs traffic)

Definitions used (also shown in the app):
  * Congestion class = V/C band, V/C = volume / (0.5 x road_capacity):
      <0.5 Free-flow, <0.8 Moderate, <1.0 Heavy, >=1.0 Severe (as in M2/M5).
  * Buffer index (travel-time reliability) = (95th percentile travel time - mean) / mean.
  * "Relative" volume/speed = value / the mean for the SAME road, hour of day and weekday-or-weekend.
    Weather is tied to time of day (fog at dawn, rain in the afternoon), so raw weather averages mix
    weather with the daily cycle; the relative values remove the cycle. They are associations, not causes.
  * Feature importance: XGBoost = total gain, Random Forest = mean decrease in impurity. Both are
    built-in measures and can favour features with many distinct values; read them as a ranking of
    what the model uses, not as proof of cause.

Usage (from flowcast/, after build_dashboard_data.py):
    python src/build_analytics_data.py
"""
from __future__ import annotations

import json
import shutil
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

FEATURES = "data/processed/flowcast_features.parquet"
OUT = Path("data/dashboard")
MODELS = Path("models")
REPORTS = Path("reports")
ORDER = ["Free-flow", "Moderate", "Heavy", "Severe"]


# ------------------------------------------------------------------ helpers
def band_idx(volume, half_capacity) -> np.ndarray:
    vc = np.asarray(volume, float) / np.asarray(half_capacity, float)
    return np.select([vc < 0.5, vc < 0.8, vc < 1.0], [0, 1, 2], default=3)


def rmse(a, b) -> float:
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


def mae(a, b) -> float:
    return float(np.mean(np.abs(np.asarray(a, float) - np.asarray(b, float))))


def mape(a, b) -> float:
    a = np.asarray(a, float)
    return float(np.mean(np.abs(a - np.asarray(b, float)) / a) * 100)


def r2(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(1 - np.sum((a - b) ** 2) / np.sum((a - a.mean()) ** 2))


# ------------------------------------------------------------------ historical tables
def prepare(df: pd.DataFrame) -> pd.DataFrame:
    d = df[["road_id", "road_name", "timestamp", "hour", "is_weekend", "traffic_volume", "avg_speed",
            "travel_time", "road_capacity", "v_c_ratio", "congestion_level", "weather_condition_clean",
            "rainfall", "visibility", "temperature"]].copy()
    d["congestion_level"] = d["congestion_level"].astype(str)
    d["date"] = d["timestamp"].dt.normalize()
    d["heavy_or_severe"] = d["congestion_level"].isin(["Heavy", "Severe"]).astype(float)
    # relative to the same road, hour of day and weekday/weekend (removes the daily cycle)
    key = ["road_id", "hour", "is_weekend"]
    for c in ("traffic_volume", "avg_speed"):
        base = d.groupby(key)[c].transform("mean")
        d[f"rel_{c}"] = d[c] / base
    return d


def hourly_profile(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby(["road_id", "is_weekend", "hour"])
    out = g.agg(mean_volume=("traffic_volume", "mean"), mean_speed=("avg_speed", "mean"),
                mean_vc=("v_c_ratio", "mean"), share_heavy_severe=("heavy_or_severe", "mean"),
                n=("traffic_volume", "size")).reset_index()
    assert out["n"].sum() == len(d), "hourly profile lost rows"
    return out


def daily_trend(d: pd.DataFrame) -> pd.DataFrame:
    out = (d.groupby(["road_id", "date"])
             .agg(mean_volume=("traffic_volume", "mean"), mean_speed=("avg_speed", "mean"),
                  n_windows=("traffic_volume", "size")).reset_index())
    assert out["n_windows"].sum() == len(d), "daily trend lost rows"
    return out


def congestion_grid(d: pd.DataFrame) -> pd.DataFrame:
    lvl = d["congestion_level"].map({c: i for i, c in enumerate(ORDER)})
    out = pd.DataFrame({"road_id": d["road_id"], "timestamp": d["timestamp"],
                        "level": lvl.fillna(-1).astype("int8")})
    assert (out["level"] >= 0).all(), "unknown congestion labels in the feature table"
    return out


def road_comparison(d: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby("road_id")
    out = pd.DataFrame({
        "road_name": g["road_name"].first(), "road_capacity": g["road_capacity"].first(),
        "n_windows": g.size(),
        "mean_volume": g["traffic_volume"].mean(), "p95_volume": g["traffic_volume"].quantile(0.95),
        "volume_cv": g["traffic_volume"].std() / g["traffic_volume"].mean(),
        "mean_speed": g["avg_speed"].mean(), "mean_vc": g["v_c_ratio"].mean(),
        "share_heavy_severe": g["heavy_or_severe"].mean(),
        "travel_time_mean": g["travel_time"].mean(), "travel_time_p95": g["travel_time"].quantile(0.95),
    })
    out["buffer_index"] = (out["travel_time_p95"] - out["travel_time_mean"]) / out["travel_time_mean"]
    pg = pred.groupby("road_id")
    out["gru_rmse_test"] = pg.apply(lambda x: rmse(x["y_volume"], x["pred_volume_gru"]), include_groups=False)
    out["gru_mape_test"] = pg.apply(lambda x: mape(x["y_volume"], x["pred_volume_gru"]), include_groups=False)
    return out.reset_index()


def _visibility_bands(vis: pd.Series) -> tuple[pd.Series, dict]:
    """Most readings sit at the sensor maximum, so quartiles collapse: use 'at the sensor maximum' plus
    terciles of the readings below it. Returns labels and an order (poorest visibility first)."""
    v = vis.dropna()
    vmax = float(v.max())
    lab = pd.Series(np.nan, index=vis.index, dtype=object)
    lab[vis >= vmax] = f"Clear view, at sensor max ({vmax:,.0f} m)"
    rest = v[v < vmax]
    order = {}
    if len(rest) >= 3:
        q = pd.qcut(rest, 3, duplicates="drop")
        names = q.apply(lambda iv: f"{iv.left:,.0f} to {iv.right:,.0f} m")
        lab[rest.index] = names.astype(str)
        for i, iv in enumerate(sorted(q.cat.categories, key=lambda c: c.left)):
            order[f"{iv.left:,.0f} to {iv.right:,.0f} m"] = i
    order[f"Clear view, at sensor max ({vmax:,.0f} m)"] = len(order)
    return lab, order


def weather_summary(d: pd.DataFrame) -> pd.DataFrame:
    parts = []
    rain = d["rainfall"]
    rb = pd.Series("Dry (0 mm)", index=d.index)
    wet = rain > 0
    if wet.sum() >= 3:
        t = pd.qcut(rain[wet], 3, labels=False, duplicates="drop")
        rb[wet] = t.map({0: "Light rain", 1: "Moderate rain", 2: "Heavy rain"}).astype(str)  # terciles of rainy hours
    vis, vis_order = _visibility_bands(d["visibility"])
    dims = {
        "Weather condition": (d["weather_condition_clean"].astype(str),
                              {"Clear": 0, "Cloudy": 1, "Rain": 2, "Fog": 3}),
        "Rainfall": (rb, {"Dry (0 mm)": 0, "Light rain": 1, "Moderate rain": 2, "Heavy rain": 3}),
        "Visibility": (vis, vis_order),
    }
    for dim, (lab, order) in dims.items():
        x = d.assign(bucket=lab).dropna(subset=["bucket"])
        g = x.groupby("bucket")
        t = g.agg(n=("traffic_volume", "size"), mean_volume=("traffic_volume", "mean"),
                  mean_speed=("avg_speed", "mean"), mean_travel_time=("travel_time", "mean"),
                  rel_volume=("rel_traffic_volume", "mean"), rel_speed=("rel_avg_speed", "mean"),
                  share_heavy_severe=("heavy_or_severe", "mean")).reset_index()
        t.insert(0, "dimension", dim)
        t["order"] = t["bucket"].map(order).fillna(99).astype(int)
        parts.append(t.sort_values("order"))
    return pd.concat(parts, ignore_index=True)


def weather_error(d: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    w = d[["road_id", "timestamp", "weather_condition_clean"]]
    x = pred.merge(w, on=["road_id", "timestamp"], how="left", validate="one_to_one")
    assert x["weather_condition_clean"].notna().all(), "test rows without a weather label"
    rows = []
    for cond, g in x.groupby("weather_condition_clean"):
        rows.append({"condition": str(cond), "n": len(g), "mean_actual": g["y_volume"].mean(),
                     "mean_predicted_gru": g["pred_volume_gru"].mean(),
                     "gru_rmse": rmse(g["y_volume"], g["pred_volume_gru"]),
                     "gru_mape": mape(g["y_volume"], g["pred_volume_gru"]),
                     "xgb_rmse": rmse(g["y_volume"], g["pred_volume_xgb"])})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ models
def model_metrics(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add(task, model, metric, value, n):
        rows.append({"task": task, "model": model, "metric": metric, "value": float(value), "n": int(n)})

    y = pred["y_volume"]
    for name, p in (("Persistence (next = now)", pred["traffic_volume"]),
                    ("XGBoost", pred["pred_volume_xgb"]), ("GRU (seed 42)", pred["pred_volume_gru"])):
        add("Volume", name, "RMSE", rmse(y, p), len(y)); add("Volume", name, "MAE", mae(y, p), len(y))
        add("Volume", name, "MAPE %", mape(y, p), len(y)); add("Volume", name, "R2", r2(y, p), len(y))
    add("Travel time", "XGBoost", "RMSE", rmse(pred["y_travel_time"], pred["pred_travel_time"]), len(pred))
    add("Travel time", "XGBoost", "MAE", mae(pred["y_travel_time"], pred["pred_travel_time"]), len(pred))
    add("Travel time", "XGBoost", "MAPE %", mape(pred["y_travel_time"], pred["pred_travel_time"]), len(pred))
    add("Travel time", "XGBoost", "R2", r2(pred["y_travel_time"], pred["pred_travel_time"]), len(pred))

    half = 0.5 * pred["road_capacity"]
    truth = pred["y_congestion"].map({c: i for i, c in enumerate(ORDER)}).to_numpy()
    cands = {"Random Forest classifier": pred["pred_congestion"].map({c: i for i, c in enumerate(ORDER)}).to_numpy(),
             "GRU volume forecast, banded": band_idx(pred["pred_volume_gru"], half),
             "XGBoost volume forecast, banded": band_idx(pred["pred_volume_xgb"], half),
             "Persistence (band today's volume)": band_idx(pred["traffic_volume"], half)}
    for name, pr in cands.items():
        add("Congestion", name, "Macro-F1", f1_score(truth, pr, labels=range(4), average="macro", zero_division=0), len(pred))
        add("Congestion", name, "Accuracy", float((truth == pr).mean()), len(pred))
        for i, f in enumerate(f1_score(truth, pr, labels=range(4), average=None, zero_division=0)):
            add("Congestion", name, f"F1 {ORDER[i]}", f, len(pred))

    ya, risk = pred["y_accident"].astype(int), pred["accident_risk"]
    flag = pred["accident_flag"].astype(bool)
    add("Accident", "XGBoost classifier", "ROC-AUC", roc_auc_score(ya, risk), len(pred))
    add("Accident", "XGBoost classifier", "PR-AUC", average_precision_score(ya, risk), len(pred))
    add("Accident", "XGBoost classifier", "Precision at threshold", float((flag & (ya == 1)).sum() / max(flag.sum(), 1)), len(pred))
    add("Accident", "XGBoost classifier", "Recall at threshold", float((flag & (ya == 1)).sum() / max((ya == 1).sum(), 1)), len(pred))
    add("Accident", "XGBoost classifier", "Positive rate", float(ya.mean()), len(pred))
    return pd.DataFrame(rows)


def _importance(model, feature_cols: list[str]) -> tuple[np.ndarray, str]:
    n = len(feature_cols)
    if hasattr(model, "get_booster"):
        scores = model.get_booster().get_score(importance_type="gain")
        v = np.zeros(n)
        pos = {c: i for i, c in enumerate(feature_cols)}
        for k, val in scores.items():
            i = pos.get(k, int(k[1:]) if k[:1] == "f" and k[1:].isdigit() else None)
            if i is not None:
                v[i] = val
        return v, "XGBoost total gain"
    return np.asarray(model.feature_importances_, float), "Random Forest mean decrease in impurity"


def feature_importance() -> pd.DataFrame:
    rows = []
    for task, label in (("volume", "Volume (XGBoost)"), ("travel_time", "Travel time (XGBoost)"),
                        ("congestion", "Congestion (Random Forest)"), ("accident", "Accident risk (XGBoost)")):
        b = joblib.load(MODELS / f"{task}_model.joblib")
        v, kind = _importance(b["model"], list(b["feature_cols"]))
        total = v.sum()
        assert total > 0, f"{task}: all-zero importances"
        share = v / total
        order = np.argsort(-share)
        for rank, i in enumerate(order, 1):
            rows.append({"task": label, "feature": b["feature_cols"][i], "importance": float(share[i]),
                         "rank": rank, "measure": kind})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ main
def main() -> None:
    pred_path = OUT / "predictions_test.parquet"
    if not pred_path.exists():
        raise SystemExit("run  python src/build_dashboard_data.py  first")
    pred = pd.read_parquet(pred_path)
    d = prepare(pd.read_parquet(FEATURES))
    print(f"feature table {len(d):,} rows, {d['road_id'].nunique()} roads; "
          f"prediction table {len(pred):,} rows")
    OUT.mkdir(parents=True, exist_ok=True)

    tables = {"hourly_profile": hourly_profile(d), "daily_trend": daily_trend(d),
              "congestion_grid": congestion_grid(d), "road_comparison": road_comparison(d, pred),
              "weather_summary": weather_summary(d), "weather_error": weather_error(d, pred)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tables["feature_importance"] = feature_importance()
    for name, t in tables.items():
        t.to_parquet(OUT / f"{name}.parquet", index=False)
        print(f"  {name:<20}{len(t):>9,} rows")
    mm = model_metrics(pred)
    mm.to_csv(OUT / "model_metrics.csv", index=False)
    print(f"  {'model_metrics':<20}{len(mm):>9,} rows")
    for src, dst in (("dl_seed_results.csv", "gru_seeds.csv"), ("dl_mt_seed_results.csv", "mt_seeds.csv")):
        if (REPORTS / src).exists():
            shutil.copy(REPORTS / src, OUT / dst); print(f"  copied {src} -> {dst}")
        else:
            print(f"  note: reports/{src} not found; that part of Model performance will be empty")

    # ---- self-checks, printed so they can be compared with earlier reports ----
    print("\nChecks:")
    all_mean = d["traffic_volume"].mean()
    from_profile = (tables["hourly_profile"]["mean_volume"] * tables["hourly_profile"]["n"]).sum() / len(d)
    print(f"  overall mean volume: raw {all_mean:.3f} vs rebuilt from hourly profile {from_profile:.3f}")
    assert abs(all_mean - from_profile) < 1e-6 * max(1, abs(all_mean)), "hourly profile does not reproduce the mean"
    g = mm[(mm["task"] == "Volume") & (mm["metric"] == "RMSE")].set_index("model")["value"]
    print(f"  volume RMSE  Persistence {g['Persistence (next = now)']:.2f} [M5 107.40] | "
          f"XGBoost {g['XGBoost']:.2f} [61.99] | GRU {g['GRU (seed 42)']:.2f} [56.70]")
    f = mm[(mm["task"] == "Congestion") & (mm["metric"] == "Macro-F1")].set_index("model")["value"]
    print("  congestion macro-F1  " + " | ".join(f"{k} {v:.4f}" for k, v in f.items()))
    print("  [M5: Random Forest 0.7520, XGBoost banded 0.7568; M6: GRU banded 0.7636 +/- 0.0027 over 5 seeds, "
          "so seed 42 alone should be close to that]")
    rc = tables["road_comparison"]
    print(f"  roads: {len(rc)}; buffer index range {rc['buffer_index'].min():.2f} to {rc['buffer_index'].max():.2f}; "
          f"share Heavy/Severe range {rc['share_heavy_severe'].min():.1%} to {rc['share_heavy_severe'].max():.1%}")
    ws = tables["weather_summary"]
    print("\nWeather: relative volume / relative speed by condition (1.00 = typical for that road and hour)")
    print(ws[ws["dimension"] == "Weather condition"][["bucket", "n", "rel_volume", "rel_speed"]]
          .round(3).to_string(index=False))
    (OUT / "analytics_meta.json").write_text(json.dumps(
        {"built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
         "feature_rows": len(d), "tables": {k: len(v) for k, v in tables.items()}}, indent=2))


if __name__ == "__main__":
    main()