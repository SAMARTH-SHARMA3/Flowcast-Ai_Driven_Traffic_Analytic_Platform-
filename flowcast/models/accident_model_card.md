# Model card — accident

**Model:** XGBoost classifier  
**Config:** n_estimators=9, max_depth=3, learning_rate=0.05, scale_pos_weight=neg/pos, seed 42  
**Target:** `target_accident_next`  
**Created:** 2026-12-05 12:20 UTC  
**File:** `models/accident_model.joblib` (model + scaler + feature list in one bundle)

## Training data
- Training window: 2025-01-01 to 2025-04-16 (122,491 rows after dropping lag/rolling NaNs)
- Features: 64; chronological train/validation/test split; scaler fit on training rows only
- Library versions: scikit-learn 1.9.1, xgboost 3.4.1, pandas 3.1.1

## Test-set performance (scored once)
- roc_auc: 0.6288
- pr_auc: 0.0186
- threshold_val_f1: 0.5739
- precision_at_threshold: 0.0256
- recall_at_threshold: 0.3231

PRD: accident ROC-AUC >= 0.75: **NOT MET**

## Why this model
Validation ROC-AUC was a tie between XGBoost (0.5782) and Logistic Regression (0.5781); XGBoost was chosen by the validation rule. Signal is weak: the best single feature (avg_speed, inverted) reaches about 0.60 AUC alone.

## Limitations
Weak model: ROC-AUC about 0.63, about 2.6% precision at the validation-chosen threshold. Treat the output as a low-confidence risk score, not an alert.

## Usage
```python
import joblib
b = joblib.load("models/accident_model.joblib")
# X_raw: DataFrame with columns b["feature_cols"] (same order, same engineering as M3)
X = b["scaler"].transform(X_raw)
pred = b["model"].predict_proba(X)[:, 1]
```
