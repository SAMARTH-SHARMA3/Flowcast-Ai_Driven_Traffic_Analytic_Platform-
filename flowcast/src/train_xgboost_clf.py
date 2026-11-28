"""
XGBoost classifier for target_congestion_next (4-class).

Usage:
    python src/train_xgboost_clf.py

Loads pre-split data from data/processed/model_data_congestion.pkl
(produced by ml_models.py).
"""

import pickle
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from ml_models import (
    prepare_model_data, classification_metrics, show_classification_report,
    CONGESTION_ORDER, logger,
)

with open("data/processed/model_data_congestion.pkl", "rb") as f:
    data = pickle.load(f)

train, val, test = data["train"], data["val"], data["test"]
feature_cols, target = data["feature_cols"], data["target"]
print(f"Training XGBoost classifier on: {target}")

X_train, X_val, X_test, y_train, y_val, y_test, scaler = prepare_model_data(
    train, val, test, feature_cols, target
)

label_to_int = {c: i for i, c in enumerate(CONGESTION_ORDER)}
# prepare_model_data returns numpy arrays, so map with a plain comprehension;
# -1 marks any label that is not in CONGESTION_ORDER.
y_train_i = np.array([label_to_int.get(v, -1) for v in np.asarray(y_train)])
y_val_i = np.array([label_to_int.get(v, -1) for v in np.asarray(y_val)])
assert (y_train_i >= 0).all() and (y_val_i >= 0).all(), \
    "Unmapped class labels — check CONGESTION_ORDER against the target values"
to_label = np.array(CONGESTION_ORDER)

# Selection rule (stated in advance): validation MACRO-F1. Early stopping
# uses validation log-loss to pick the number of trees; test is scored once.
print("Model selection metric (validation): MACRO-F1")

depth_grid = [4, 6, 8]
weight_grid = [None, "balanced"]   # "balanced" -> per-row sample weights
MAX_TREES = 2000
LR = 0.1

def make_model(depth, n_trees, early=None):
    return XGBClassifier(
        n_estimators=n_trees, max_depth=depth, learning_rate=LR,
        objective="multi:softprob", eval_metric="mlogloss",
        tree_method="hist", early_stopping_rounds=early,
        random_state=42, n_jobs=-1,
    )

print("\n=== XGBoost classifier — grid search (validation set) ===")
results = []
for depth in depth_grid:
    for cw in weight_grid:
        sw = compute_sample_weight("balanced", y_train_i) if cw == "balanced" else None
        clf = make_model(depth, MAX_TREES, early=50)
        clf.fit(X_train, y_train_i, sample_weight=sw,
                eval_set=[(X_val, y_val_i)], verbose=False)
        best_iter = clf.best_iteration

        val_pred = to_label[clf.predict(X_val)]
        train_f1 = f1_score(
            y_train, to_label[clf.predict(X_train)], labels=CONGESTION_ORDER,
            average="macro", zero_division=0,
        )
        val_res = classification_metrics(
            y_val, val_pred, CONGESTION_ORDER,
            label=f"depth={depth}, class_weight={cw}, trees={best_iter + 1}, Val",
        )
        results.append({
            "max_depth": depth, "class_weight": cw, "n_trees": best_iter + 1,
            "train_macro_f1": train_f1,
            "val_macro_f1": val_res["macro_f1"],
            "val_accuracy": val_res["accuracy"],
        })
        if best_iter + 1 >= MAX_TREES - 1:
            print(f"NOTE: depth={depth}, class_weight={cw} used the full {MAX_TREES} trees "
                  "(ceiling hit) — raise MAX_TREES for a fair comparison.")

print("\nAll configurations, sorted by validation macro-F1:")
print(pd.DataFrame(results).sort_values("val_macro_f1", ascending=False)
      .round(4).to_string(index=False))

best = max(results, key=lambda r: r["val_macro_f1"])
best_depth, best_cw, best_trees = best["max_depth"], best["class_weight"], best["n_trees"]
print(f"\nSelected: max_depth={best_depth}, class_weight={best_cw}, n_trees={best_trees} "
      f"(validation macro-F1: {best['val_macro_f1']:.4f})")

if best_depth in (depth_grid[0], depth_grid[-1]):
    print(f"NOTE: best depth ({best_depth}) is at an edge of the grid — consider widening it.")

# ============================================================
# Final model: refit with the selected tree count (no early
# stopping), evaluated once on TEST
# ============================================================
print(f"\n=== XGBoost classifier (depth={best_depth}, class_weight={best_cw}, "
      f"trees={best_trees}, final) ===")
sw = compute_sample_weight("balanced", y_train_i) if best_cw == "balanced" else None
clf_final = make_model(best_depth, best_trees, early=None)
clf_final.fit(X_train, y_train_i, sample_weight=sw, verbose=False)

res = classification_metrics(
    y_test, to_label[clf_final.predict(X_test)], CONGESTION_ORDER, label="Test (final)"
)
show_classification_report(res, CONGESTION_ORDER)

print(f"\nReference (test): persistence 0.6111; majority-class 0.1876; "
      f"Decision Tree 0.7449; Random Forest 0.7520; PRD target >= 0.80")
print(f"This model:       macro-F1 {res['macro_f1']:.4f}")

importances = pd.Series(clf_final.feature_importances_, index=feature_cols).sort_values(ascending=False)
print("\nTop 10 feature importances:")
print(importances.head(10))