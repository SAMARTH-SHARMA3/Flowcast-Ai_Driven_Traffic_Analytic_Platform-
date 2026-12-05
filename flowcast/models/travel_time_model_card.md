# Model card — travel_time

**Model:** XGBoost regressor  
**Config:** n_estimators=439, max_depth=4, learning_rate=0.05, tree_method=hist, seed 42  
**Target:** `target_travel_time_next`  
**Created:** 2026-12-05 11:12 UTC  
**File:** `models/travel_time_model.joblib` (model + scaler + feature list in one bundle)

## Training data
- Training window: 2025-01-01 to 2025-04-16 (122,491 rows after dropping lag/rolling NaNs)
- Features: 64; chronological train/validation/test split; scaler fit on training rows only
- Library versions: scikit-learn 1.9.1, xgboost 3.4.1, pandas 3.1.1

## Test-set performance (scored once)
- rmse: 1.0937
- mae: 0.4490
- mape: 9.5325
- r2: 0.8260

PRD sets no numeric threshold for travel time: **n/a**

## Why this model
Best on validation RMSE (1.068), on test, and in 4 of 4 time-series CV folds (mean RMSE 1.118 +/- 0.074).

## Limitations
Same data scope as volume. Travel time is dominated by the current travel time, so accuracy depends on that feature being available at prediction time.

## Usage
```python
import joblib
b = joblib.load("models/travel_time_model.joblib")
# X_raw: DataFrame with columns b["feature_cols"] (same order, same engineering as M3)
X = b["scaler"].transform(X_raw)
pred = b["model"].predict(X)
```
