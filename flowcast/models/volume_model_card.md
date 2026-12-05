# Model card — volume

**Model:** XGBoost regressor  
**Config:** n_estimators=114, max_depth=8, learning_rate=0.1, tree_method=hist, seed 42  
**Target:** `target_volume_next`  
**Created:** 2026-12-05 11:12 UTC  
**File:** `models/volume_model.joblib` (model + scaler + feature list in one bundle)

## Training data
- Training window: 2025-01-01 to 2025-04-16 (122,491 rows after dropping lag/rolling NaNs)
- Features: 61; chronological train/validation/test split; scaler fit on training rows only
- Library versions: scikit-learn 1.9.1, xgboost 3.4.1, pandas 3.1.1

## Test-set performance (scored once)
- rmse: 61.9911
- mae: 41.8126
- mape: 9.9793
- r2: 0.9537

PRD: volume MAPE <= 12%: **MET**

## Why this model
Validation MAPE was a tie between Random Forest (10.10%) and XGBoost (10.11%). XGBoost was chosen on time-series CV stability (best in 4 of 4 folds, mean MAPE 11.08 +/- 1.00%) and cost (about 1.9 s to fit vs 60.8 s for Random Forest).

## Limitations
Trained on one period (Jan-Apr 2025) across 25 road segments; not validated on other seasons or roads. Needs the previous windows' lag features at inference time.

## Usage
```python
import joblib
b = joblib.load("models/volume_model.joblib")
# X_raw: DataFrame with columns b["feature_cols"] (same order, same engineering as M3)
X = b["scaler"].transform(X_raw)
pred = b["model"].predict(X)
```
