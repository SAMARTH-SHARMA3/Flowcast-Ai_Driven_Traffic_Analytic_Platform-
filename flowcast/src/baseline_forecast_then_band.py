"""
"Forecast volume, then band" baseline for target_congestion_next.

Predict next-window volume with the Decision Tree regressor, divide by the
road's capacity to get a predicted V/C ratio, then apply the same bands as
M2's derive_congestion_level. Scored once on the test set against the real
congestion label. No tuning happens here.

Usage:
    python src/baseline_forecast_then_band.py
"""

import pickle
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from ml_models import (
    prepare_model_data, regression_metrics, classification_metrics,
    show_classification_report, CONGESTION_ORDER, logger,
)

with open("data/processed/model_data_volume.pkl", "rb") as f:
    data = pickle.load(f)

train, val, test = data["train"], data["val"], data["test"]
feature_cols, target = data["feature_cols"], data["target"]
print(f"Forecast-then-band baseline: volume target = {target}")

X_train, X_val, X_test, y_train, y_val, y_test, scaler = prepare_model_data(
    train, val, test, feature_cols, target
)

# prepare_model_data may drop NaN rows; predictions must line up with the
# test frame row-for-row, or capacity and labels would be misaligned.
assert len(y_test) == len(test), (
    f"Test rows were dropped ({len(test)} -> {len(y_test)}); align the frame "
    "before using road_capacity / congestion labels."
)
for col in ("road_capacity", "target_congestion_next"):
    assert col in test.columns, f"'{col}' missing from the test frame"

# Verified in a notebook: traffic_volume / (v_c_ratio * road_capacity) == 0.5 on every row,
# i.e. V/C = traffic_volume / (0.5 * road_capacity). road_capacity is per hour;
# volume is per 30-minute window.
WINDOW_FRACTION = 0.5
capacity = WINDOW_FRACTION * test["road_capacity"].to_numpy(dtype=float)
true_label = np.asarray(test["target_congestion_next"])

# Same thresholds as M2's derive_congestion_level (must match clean.py)
def band(vc):
    return np.select(
        [vc < 0.5, vc < 0.8, vc < 1.0],
        ["Free-flow", "Moderate", "Heavy"],
        default="Severe",
    )

# ---- Sanity check: banding the TRUE next volume should recover the label ----
# (~99.6% by the crosstab; confirms capacity and alignment are right)
oracle = classification_metrics(
    true_label, band(np.asarray(y_test, dtype=float) / capacity),
    CONGESTION_ORDER, label="Oracle (true next volume, banded)",
)

# ---- Volume regressors at their selected configs ----
volume_models = {
    "Decision Tree (depth 10)": DecisionTreeRegressor(max_depth=10, random_state=42),
    "Random Forest (200 trees, depth None)": RandomForestRegressor(
        n_estimators=200, max_depth=None, random_state=42, n_jobs=-1),
    "XGBoost (depth 8, lr 0.1, 114 rounds)": XGBRegressor(
        n_estimators=114, max_depth=8, learning_rate=0.1,
        tree_method="hist", random_state=42, n_jobs=-1),
}

band_f1 = {}
for name, reg in volume_models.items():
    reg.fit(X_train, y_train)
    pred_volume = reg.predict(X_test)
    regression_metrics(y_test, pred_volume, label=f"{name} — volume forecast, Test")
    res = classification_metrics(
        true_label, band(pred_volume / capacity), CONGESTION_ORDER,
        label=f"{name} — forecast-then-band, Test",
    )
    show_classification_report(res, CONGESTION_ORDER)
    band_f1[name] = res["macro_f1"]

print(f"\nReference (test): persistence 0.6111; majority-class 0.1876; Decision Tree 0.7449; "
      f"Random Forest 0.7520; XGBoost 0.7555; Linear SVM 0.7210; PRD target >= 0.80")
for name, f1 in band_f1.items():
    print(f"Forecast-then-band, {name}: macro-F1 {f1:.4f}")
print(f"Oracle ceiling: macro-F1 {oracle['macro_f1']:.4f}")