"""Does the missing-window issue (rows not exactly 30 min apart) change M5's volume result?

Read-only diagnostic. Rebuilds the M5 volume test set, refits the selected XGBoost
(depth 8, lr 0.1, 114 rounds, seed 42), then scores the test rows in two groups:
  clean    : next row, previous row and the row 48 back are all exactly the expected time apart
  affected : at least one of those is off-grid
"""
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

import ml_models as m

TARGET = "target_volume_next"
STEP = pd.Timedelta(minutes=30)

df = pd.read_parquet("data/processed/flowcast_features.parquet")
df = m.add_forecast_targets(df)               # sorted by road_id, timestamp
feature_cols = m.get_feature_columns(df, TARGET)   # chosen BEFORE adding the gap columns

g = df.groupby("road_id")["timestamp"]
df["_next_ok"] = (g.shift(-1) - df["timestamp"]) == STEP
df["_prev_ok"] = (df["timestamp"] - g.shift(1)) == STEP
df["_lag48_ok"] = (df["timestamp"] - g.shift(48)) == 48 * STEP
df["_lag48_dev_min"] = ((df["timestamp"] - g.shift(48)) - 48 * STEP).dt.total_seconds() / 60

# M5 dropped the 25 rows with no next-window target BEFORE splitting (README); do the same
df = df.dropna(subset=[TARGET]).reset_index(drop=True)

train, val, test = m.time_based_split(df)
X_train, X_val, X_test, y_train, y_val, y_test, _ = m.prepare_model_data(
    train, val, test, feature_cols, TARGET)

test_c = test.dropna(subset=feature_cols + [TARGET])      # same rule prepare_model_data uses
assert len(test_c) == len(y_test), "row alignment lost"

model = XGBRegressor(n_estimators=114, max_depth=8, learning_rate=0.1,
                     random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
pred = model.predict(X_test)

clean = (test_c["_next_ok"] & test_c["_prev_ok"] & test_c["_lag48_ok"]).to_numpy()

print("\n=== Gap impact on the volume test set ===")
print(f"test rows: {len(test_c)}   clean: {clean.sum()} ({clean.mean():.1%})   "
      f"affected: {(~clean).sum()} ({(~clean).mean():.1%})")
print(f"  next window off-grid: {(~test_c['_next_ok']).sum()}   "
      f"previous off-grid: {(~test_c['_prev_ok']).sum()}   "
      f"lag-48 off-grid: {(~test_c['_lag48_ok']).sum()}")
print("\nAll test rows (should reproduce M5: MAPE 9.98, RMSE 61.99):")
print(m.regression_metrics(y_test, pred, "all"))
print("\nClean rows only:")
print(m.regression_metrics(y_test[clean], pred[clean], "clean"))
print("\nAffected rows only:")
print(m.regression_metrics(y_test[~clean], pred[~clean], "affected"))

nxt = (~test_c["_next_ok"]).to_numpy()
prv = (~test_c["_prev_ok"]).to_numpy()
print(f"\nRows whose NEXT window is off-grid ({nxt.sum()} rows; target is 60+ min ahead):")
print(m.regression_metrics(y_test[nxt], pred[nxt], "next-off-grid"))
print(f"\nRows whose PREVIOUS window is off-grid ({prv.sum()} rows):")
print(m.regression_metrics(y_test[prv], pred[prv], "prev-off-grid"))
print("\nHow far lag_48 is from exactly 24 h back, in minutes (0 = exact):")
print(test_c["_lag48_dev_min"].value_counts().head(8))