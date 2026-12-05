"""
Export the selected classical models (PRD FR-12: persist and reload models for
inference without retraining) together with a model card for each.

Selected models (see the model-selection write-up):
  volume       XGBoost regressor      (depth 8, lr 0.1, 114 rounds)
  travel_time  XGBoost regressor      (depth 4, lr 0.05, 439 rounds)
  congestion   Random Forest          (100 trees, depth 15)
  accident     XGBoost classifier     (depth 3, 9 trees, scale_pos_weight = neg/pos)

Each model is fit on the TRAINING window only (so the saved model matches the
reported test numbers), saved with its scaler and feature list in one joblib
bundle, then reloaded and checked to reproduce its predictions.

Usage:
    python src/export_models.py                  # all four
    python src/export_models.py --only volume    # one task
"""

import argparse
import pickle
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from xgboost import XGBClassifier, XGBRegressor

from ml_models import (
    prepare_model_data, regression_metrics, classification_metrics,
    CONGESTION_ORDER, logger,
)

OUT_DIR = Path("models")
SIZE_WARN_MB = 90   # GitHub rejects files over 100 MB

# ------------------------------------------------------------
# What to export: model, config, rationale, limits, expected test metric
# (the expected values come from the earlier runs; a mismatch is flagged)
# ------------------------------------------------------------
SPECS = {
    "volume": {
        "pkl": "volume", "kind": "regression",
        "model_name": "XGBoost regressor",
        "config": "n_estimators=114, max_depth=8, learning_rate=0.1, tree_method=hist, seed 42",
        "build": lambda y: XGBRegressor(n_estimators=114, max_depth=8, learning_rate=0.1,
                                        tree_method="hist", random_state=42, n_jobs=-1),
        "rationale": ("Validation MAPE was a tie between Random Forest (10.10%) and XGBoost (10.11%). "
                      "XGBoost was chosen on time-series CV stability (best in 4 of 4 folds, mean MAPE "
                      "11.08 +/- 1.00%) and cost (about 1.9 s to fit vs 60.8 s for Random Forest)."),
        "target_text": "PRD: volume MAPE <= 12%",
        "expect": ("mape", 9.98, 0.05),
    },
    "travel_time": {
        "pkl": "travel_time", "kind": "regression",
        "model_name": "XGBoost regressor",
        "config": "n_estimators=439, max_depth=4, learning_rate=0.05, tree_method=hist, seed 42",
        "build": lambda y: XGBRegressor(n_estimators=439, max_depth=4, learning_rate=0.05,
                                        tree_method="hist", random_state=42, n_jobs=-1),
        "rationale": ("Best on validation RMSE (1.068), on test, and in 4 of 4 time-series CV folds "
                      "(mean RMSE 1.118 +/- 0.074)."),
        "target_text": "PRD sets no numeric threshold for travel time",
        "expect": ("rmse", 1.09, 0.02),
    },
    "congestion": {
        "pkl": "congestion", "kind": "classification",
        "model_name": "Random Forest classifier",
        "config": "n_estimators=100, max_depth=15, class_weight=None, seed 42",
        "build": lambda y: RandomForestClassifier(n_estimators=100, max_depth=15,
                                                  random_state=42, n_jobs=-1),
        "rationale": ("Random Forest and XGBoost were statistically tied (validation macro-F1 0.7420 vs "
                      "0.7459; CV mean 0.7474 vs 0.7439). Random Forest was chosen by the tie-break "
                      "policy: higher CV mean, lower fold variance (0.011 vs 0.015) and lower fit and "
                      "predict cost."),
        "target_text": "PRD: congestion macro-F1 >= 0.80",
        "expect": ("macro_f1", 0.7520, 0.003),
    },
    "accident": {
        "pkl": "accident", "kind": "binary",
        "model_name": "XGBoost classifier",
        "config": "n_estimators=9, max_depth=3, learning_rate=0.05, scale_pos_weight=neg/pos, seed 42",
        "build": lambda y: XGBClassifier(
            n_estimators=9, max_depth=3, learning_rate=0.05,
            scale_pos_weight=float((y == 0).sum()) / max(float((y == 1).sum()), 1.0),
            eval_metric="auc", tree_method="hist", random_state=42, n_jobs=-1),
        "rationale": ("Validation ROC-AUC was a tie between XGBoost (0.5782) and Logistic Regression "
                      "(0.5781); XGBoost was chosen by the validation rule. Signal is weak: the best "
                      "single feature (avg_speed, inverted) reaches about 0.60 AUC alone."),
        "target_text": "PRD: accident ROC-AUC >= 0.75",
        "expect": ("roc_auc", 0.6288, 0.005),
    },
}

LIMITS = {
    "volume": "Trained on one period (Jan-Apr 2025) across 25 road segments; not validated on other seasons or roads. Needs the previous windows' lag features at inference time.",
    "travel_time": "Same data scope as volume. Travel time is dominated by the current travel time, so accuracy depends on that feature being available at prediction time.",
    "congestion": "Congestion label is essentially the V/C band (V/C = traffic_volume / (0.5 x road_capacity)), so errors concentrate where next-window V/C is near a band boundary. Heavy and Severe are the weakest classes.",
    "accident": "Weak model: ROC-AUC about 0.63, about 2.6% precision at the validation-chosen threshold. Treat the output as a low-confidence risk score, not an alert.",
}

parser = argparse.ArgumentParser()
parser.add_argument("--only", choices=list(SPECS), default=None)
args = parser.parse_args()
tasks = [args.only] if args.only else list(SPECS)
OUT_DIR.mkdir(exist_ok=True)

summary = []
for task in tasks:
    spec = SPECS[task]
    print(f"\n{'=' * 60}\nEXPORT: {task} — {spec['model_name']}\n{'=' * 60}")

    with open(f"data/processed/model_data_{spec['pkl']}.pkl", "rb") as f:
        data = pickle.load(f)
    train, val, test = data["train"], data["val"], data["test"]
    feature_cols, target = data["feature_cols"], data["target"]

    X_tr, X_va, X_te, y_tr, y_va, y_te, scaler = prepare_model_data(
        train, val, test, feature_cols, target
    )
    if spec["kind"] == "regression":
        y_tr, y_va, y_te = (np.asarray(y, dtype=float) for y in (y_tr, y_va, y_te))
    elif spec["kind"] == "binary":
        y_tr, y_va, y_te = (np.asarray(y).astype(int) for y in (y_tr, y_va, y_te))
    else:
        y_tr, y_va, y_te = (np.asarray(y) for y in (y_tr, y_va, y_te))

    # ---- Fit on the training window only ----
    model = spec["build"](y_tr)
    model.fit(X_tr, y_tr)

    # ---- Test metrics + predictions to check after reload ----
    threshold = None
    if spec["kind"] == "regression":
        pred = model.predict(X_te)
        m = regression_metrics(y_te, pred, label=f"{task} Test")
        metrics = {k: float(m[k]) for k in ("rmse", "mae", "mape", "r2")}
    elif spec["kind"] == "classification":
        pred = model.predict(X_te)
        m = classification_metrics(y_te, pred, CONGESTION_ORDER, label=f"{task} Test")
        metrics = {"macro_f1": float(m["macro_f1"]), "accuracy": float(m["accuracy"])}
    else:
        pred = model.predict_proba(X_te)[:, 1]
        s_val = model.predict_proba(X_va)[:, 1]
        p, r, t = precision_recall_curve(y_va, s_val)
        f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
        threshold = float(t[int(np.argmax(f1))])          # chosen on VALIDATION
        hit = pred >= threshold
        metrics = {
            "roc_auc": float(roc_auc_score(y_te, pred)),
            "pr_auc": float(average_precision_score(y_te, pred)),
            "threshold_val_f1": threshold,
            "precision_at_threshold": float(((hit) & (y_te == 1)).sum() / max(hit.sum(), 1)),
            "recall_at_threshold": float(((hit) & (y_te == 1)).sum() / max((y_te == 1).sum(), 1)),
        }
        print(f"accident Test — ROC-AUC {metrics['roc_auc']:.4f}, PR-AUC {metrics['pr_auc']:.4f}")

    key, expected, tol = spec["expect"]
    flag = "OK" if abs(metrics[key] - expected) <= tol else "MISMATCH — differs from the earlier run!"
    print(f"Reproduces earlier result? {key} = {metrics[key]:.4f} (expected about {expected}) -> {flag}")

    # ---- Save one bundle: model + scaler + features (+ labels/threshold) ----
    bundle = {
        "task": task, "model": model, "scaler": scaler,
        "feature_cols": feature_cols, "target": target,
        "labels": CONGESTION_ORDER if spec["kind"] == "classification" else None,
        "threshold": threshold,
        "library_versions": {"sklearn": sklearn.__version__, "xgboost": xgboost.__version__,
                             "pandas": pd.__version__, "numpy": np.__version__},
    }
    path = OUT_DIR / f"{task}_model.joblib"
    joblib.dump(bundle, path, compress=3)
    size_mb = path.stat().st_size / 1e6
    print(f"Saved {path} ({size_mb:.1f} MB)")
    if size_mb > SIZE_WARN_MB:
        print(f"WARNING: {size_mb:.0f} MB is close to GitHub's 100 MB limit — gitignore this file "
              "or shrink the model.")

    # ---- Reload and confirm: no retraining needed, same predictions ----
    loaded = joblib.load(path)
    if spec["kind"] == "binary":
        pred2 = loaded["model"].predict_proba(X_te)[:, 1]
    else:
        pred2 = loaded["model"].predict(X_te)
    same = (np.array_equal(pred, pred2) if spec["kind"] == "classification"
            else np.allclose(pred, pred2, rtol=0, atol=1e-9))
    print(f"Reload check — identical predictions on the test slice: {same}")
    assert same, "Reloaded model does not reproduce its predictions"

    # Inference path: raw features -> saved scaler -> same matrix the model saw?
    try:
        kept = test[feature_cols + [target]].notna().all(axis=1).to_numpy()
        raw = test.loc[kept, loaded["feature_cols"]]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            X_again = loaded["scaler"].transform(raw)
        if X_again.shape == X_te.shape:
            diff = float(np.abs(X_again - X_te).max())
            print(f"Scaler check — max |difference| vs training pipeline: {diff:.2e}")
        else:
            print(f"Scaler check skipped: shape {X_again.shape} vs {X_te.shape}")
    except Exception as exc:
        print(f"Scaler check could not run ({type(exc).__name__}: {exc})")

    # ---- Model card ----
    status = ""
    if task == "volume":
        status = "MET" if metrics["mape"] <= 12 else "NOT MET"
    elif task == "congestion":
        status = "MET" if metrics["macro_f1"] >= 0.80 else "NOT MET"
    elif task == "accident":
        status = "MET" if metrics["roc_auc"] >= 0.75 else "NOT MET"
    metric_lines = "\n".join(f"- {k}: {v:.4f}" for k, v in metrics.items())
    card = f"""# Model card — {task}

**Model:** {spec['model_name']}  
**Config:** {spec['config']}  
**Target:** `{target}`  
**Created:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}  
**File:** `models/{task}_model.joblib` (model + scaler + feature list in one bundle)

## Training data
- Training window: {pd.Timestamp(train['timestamp'].min()).date()} to {pd.Timestamp(train['timestamp'].max()).date()} ({len(X_tr):,} rows after dropping lag/rolling NaNs)
- Features: {len(feature_cols)}; chronological train/validation/test split; scaler fit on training rows only
- Library versions: scikit-learn {sklearn.__version__}, xgboost {xgboost.__version__}, pandas {pd.__version__}

## Test-set performance (scored once)
{metric_lines}

{spec['target_text']}: **{status or 'n/a'}**

## Why this model
{spec['rationale']}

## Limitations
{LIMITS[task]}

## Usage
```python
import joblib
b = joblib.load("models/{task}_model.joblib")
# X_raw: DataFrame with columns b["feature_cols"] (same order, same engineering as M3)
X = b["scaler"].transform(X_raw)
pred = b["model"].{"predict_proba(X)[:, 1]" if spec["kind"] == "binary" else "predict(X)"}
```
"""
    (OUT_DIR / f"{task}_model_card.md").write_text(card, encoding="utf-8")
    summary.append({"task": task, "model": spec["model_name"], "size_mb": round(size_mb, 1),
                    key: round(metrics[key], 4), "target": status or "n/a"})

print("\n=== Export summary ===")
print(pd.DataFrame(summary).to_string(index=False))
print(f"\nFiles are in {OUT_DIR}/ — one .joblib bundle and one model card per task.")