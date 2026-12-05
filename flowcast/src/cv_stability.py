"""
Time-series cross-validation stability of the selected classical models
(PRD 11.3 / 11.4: stability across CV folds, inference cost).

Forward-chaining (expanding-window) CV on the TRAINING window only — the
validation and test slices are never touched. The training window's unique
timestamps are cut into N_BLOCKS contiguous blocks; fold i trains on blocks
0..i-1 and tests on block i. Each model is run at the configuration already
selected on the validation slice (no re-tuning here).

NOTE: this measures stability of the selected configs. It does not replace a
CV-based hyperparameter search; the README states that tuning used a single
chronological validation slice.

Usage:
    python src/cv_stability.py --task volume
    python src/cv_stability.py --task travel_time
    python src/cv_stability.py --task congestion
"""

import argparse
import pickle
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier, XGBRegressor

from ml_models import (
    prepare_model_data, regression_metrics, classification_metrics,
    CONGESTION_ORDER, logger,
)

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="volume", choices=["volume", "travel_time", "congestion"])
parser.add_argument("--blocks", type=int, default=5,
                    help="Number of contiguous time blocks (gives blocks-1 folds)")
args = parser.parse_args()
task = args.task

with open(f"data/processed/model_data_{task}.pkl", "rb") as f:
    data = pickle.load(f)

frame = data["train"]                      # training window only
feature_cols, target = data["feature_cols"], data["target"]
assert "timestamp" in frame.columns, "Training frame has no 'timestamp' column"
print(f"Time-series CV stability — task: {task}, target: {target}")

# ------------------------------------------------------------
# Selected configurations (from the validation-slice searches)
# ------------------------------------------------------------
LABEL_TO_INT = {c: i for i, c in enumerate(CONGESTION_ORDER)}
TO_LABEL = np.array(CONGESTION_ORDER)

def sk_model(make):
    """Wrap an sklearn-style constructor: returns fit_predict(X_tr, y_tr, X_te)."""
    def fit_predict(X_tr, y_tr, X_te):
        m = make()
        t0 = time.perf_counter()
        m.fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        pred = m.predict(X_te)
        pred_ms_per_1k = (time.perf_counter() - t0) / len(X_te) * 1e6
        return pred, fit_s, pred_ms_per_1k
    return fit_predict

def xgb_clf_balanced(X_tr, y_tr, X_te):
    """XGBoost needs integer labels; 'balanced' = per-row sample weights."""
    y_int = np.array([LABEL_TO_INT[v] for v in y_tr])
    m = XGBClassifier(
        n_estimators=423, max_depth=6, learning_rate=0.1,
        objective="multi:softprob", tree_method="hist", random_state=42, n_jobs=-1,
    )
    t0 = time.perf_counter()
    m.fit(X_tr, y_int, sample_weight=compute_sample_weight("balanced", y_int))
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    pred = TO_LABEL[m.predict(X_te)]
    pred_ms_per_1k = (time.perf_counter() - t0) / len(X_te) * 1e6
    return pred, fit_s, pred_ms_per_1k

if task == "volume":
    primary, higher_is_better = "mape", False
    persist_col = "traffic_volume"
    models = {
        "Linear Regression": sk_model(lambda: LinearRegression()),
        "Decision Tree (depth 10)": sk_model(lambda: DecisionTreeRegressor(max_depth=10, random_state=42)),
        "Random Forest (200, depth None)": sk_model(lambda: RandomForestRegressor(
            n_estimators=200, max_depth=None, random_state=42, n_jobs=-1)),
        "XGBoost (depth 8, lr 0.1, 114 rounds)": sk_model(lambda: XGBRegressor(
            n_estimators=114, max_depth=8, learning_rate=0.1,
            tree_method="hist", random_state=42, n_jobs=-1)),
    }
elif task == "travel_time":
    primary, higher_is_better = "rmse", False
    persist_col = "travel_time"
    models = {
        "Linear Regression": sk_model(lambda: LinearRegression()),
        "Decision Tree (depth 8)": sk_model(lambda: DecisionTreeRegressor(max_depth=8, random_state=42)),
        "Random Forest (200, depth 10)": sk_model(lambda: RandomForestRegressor(
            n_estimators=200, max_depth=10, random_state=42, n_jobs=-1)),
        "XGBoost (depth 4, lr 0.05, 439 rounds)": sk_model(lambda: XGBRegressor(
            n_estimators=439, max_depth=4, learning_rate=0.05,
            tree_method="hist", random_state=42, n_jobs=-1)),
    }
else:  # congestion
    primary, higher_is_better = "macro_f1", True
    persist_col = "congestion_level"
    models = {
        "Decision Tree (depth 10)": sk_model(lambda: DecisionTreeClassifier(max_depth=10, random_state=42)),
        "Random Forest (100, depth 15)": sk_model(lambda: RandomForestClassifier(
            n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)),
        "XGBoost (depth 6, balanced, 423 trees)": xgb_clf_balanced,
    }

# ------------------------------------------------------------
# Forward-chaining folds over the training window's timeline
# ------------------------------------------------------------
timestamps = np.sort(frame["timestamp"].unique())
blocks = np.array_split(timestamps, args.blocks)
print(f"Training window: {len(frame)} rows, {len(timestamps)} timestamps, "
      f"{args.blocks} blocks -> {args.blocks - 1} folds")

rows = []
for i in range(1, args.blocks):
    train_ts = np.concatenate(blocks[:i])
    test_ts = blocks[i]
    f_train = frame[frame["timestamp"].isin(train_ts)]
    f_test = frame[frame["timestamp"].isin(test_ts)]
    print(f"\n--- Fold {i}: train {len(f_train)} rows "
          f"({pd.Timestamp(train_ts[0]).date()} to {pd.Timestamp(train_ts[-1]).date()}), "
          f"test {len(f_test)} rows "
          f"({pd.Timestamp(test_ts[0]).date()} to {pd.Timestamp(test_ts[-1]).date()}) ---")

    # Scaler is fit on the fold's training rows only; the test block is
    # passed as both the 'val' and 'test' slots (only the test output is used).
    X_tr, X_te, _, y_tr, y_te, _, _ = prepare_model_data(
        f_train, f_test, f_test, feature_cols, target
    )
    if task == "congestion":
        y_tr, y_te = np.asarray(y_tr), np.asarray(y_te)
    else:
        y_tr, y_te = np.asarray(y_tr, dtype=float), np.asarray(y_te, dtype=float)

    def score(pred, label):
        if task == "congestion":
            return classification_metrics(y_te, pred, CONGESTION_ORDER, label=label)
        return regression_metrics(y_te, pred, label=label)

    # Persistence reference (next = current). Needs the same rows that
    # prepare_model_data kept, so check the lengths line up first.
    mask = f_test[feature_cols + [target]].notna().all(axis=1).to_numpy()
    if mask.sum() == len(y_te):
        pers = f_test.loc[mask, persist_col].to_numpy()
        if task == "congestion":
            pers = np.asarray(pers)
        m = score(pers, f"Fold {i} Persistence")
        rows.append({"fold": i, "model": "Persistence", primary: m[primary],
                     "fit_s": 0.0, "pred_ms_per_1k": 0.0})
    else:
        print("WARNING: persistence skipped — row alignment with prepare_model_data differs")

    for name, fit_predict in models.items():
        pred, fit_s, pred_ms = fit_predict(X_tr, y_tr, X_te)
        m = score(pred, f"Fold {i} {name}")
        rows.append({"fold": i, "model": name, primary: m[primary],
                     "fit_s": fit_s, "pred_ms_per_1k": pred_ms})

# ------------------------------------------------------------
# Summary: stability of the primary metric, plus inference cost
# ------------------------------------------------------------
res = pd.DataFrame(rows)
direction = "higher is better" if higher_is_better else "lower is better"
print(f"\n=== {task}: {primary.upper()} per fold ({direction}) ===")
print(res.pivot(index="model", columns="fold", values=primary).round(4).to_string())

summary = res.groupby("model").agg(
    mean=(primary, "mean"), std=(primary, "std"),
    best_fold=(primary, "max" if higher_is_better else "min"),
    worst_fold=(primary, "min" if higher_is_better else "max"),
    fit_s=("fit_s", "mean"), predict_ms_per_1k_rows=("pred_ms_per_1k", "mean"),
)
summary["std/mean"] = summary["std"] / summary["mean"]
summary = summary.sort_values("mean", ascending=not higher_is_better)
print(f"\n=== {task}: {primary.upper()} across folds (mean, std) and cost ===")
print(summary.round(4).to_string())

fitted = res[res["model"] != "Persistence"]
pick = (fitted.loc[fitted.groupby("fold")[primary].idxmax()] if higher_is_better
        else fitted.loc[fitted.groupby("fold")[primary].idxmin()])
print("\nBest fitted model per fold (ranking stability):")
print(pick.set_index("fold")["model"].to_string())
print("\nFold wins:")
print(pick["model"].value_counts().to_string())
print("\nNote: folds differ in both training size (expanding window) and test "
      "period, so std reflects data volume and drift together.")