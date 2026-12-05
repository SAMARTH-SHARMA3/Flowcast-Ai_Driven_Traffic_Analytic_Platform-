# Model card — congestion

**Model:** Random Forest classifier  
**Config:** n_estimators=100, max_depth=15, class_weight=None, seed 42  
**Target:** `target_congestion_next`  
**Created:** 2026-12-05 11:05 UTC  
**File:** `models/congestion_model.joblib` (model + scaler + feature list in one bundle)

## Training data
- Training window: 2025-01-01 to 2025-04-16 (122,491 rows after dropping lag/rolling NaNs)
- Features: 64; chronological train/validation/test split; scaler fit on training rows only
- Library versions: scikit-learn 1.9.1, xgboost 3.4.1, pandas 3.1.1

## Test-set performance (scored once)
- macro_f1: 0.7520
- accuracy: 0.8666

PRD: congestion macro-F1 >= 0.80: **NOT MET**

## Why this model
Random Forest and XGBoost were statistically tied (validation macro-F1 0.7420 vs 0.7459; CV mean 0.7474 vs 0.7439). Random Forest was chosen by the tie-break policy: higher CV mean, lower fold variance (0.011 vs 0.015) and lower fit and predict cost.

## Limitations
Congestion label is essentially the V/C band (V/C = traffic_volume / (0.5 x road_capacity)), so errors concentrate where next-window V/C is near a band boundary. Heavy and Severe are the weakest classes.

## Usage
```python
import joblib
b = joblib.load("models/congestion_model.joblib")
# X_raw: DataFrame with columns b["feature_cols"] (same order, same engineering as M3)
X = b["scaler"].transform(X_raw)
pred = b["model"].predict(X)
```
