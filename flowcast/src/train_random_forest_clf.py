"""
Random Forest classifier for target_congestion_next (4-class).

Usage:
    python src/train_random_forest_clf.py

Loads pre-split data from data/processed/model_data_congestion.pkl
(produced by ml_models.py).
"""

import pickle
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

from ml_models import (
    prepare_model_data, classification_metrics, show_classification_report,
    CONGESTION_ORDER, logger,
)

with open("data/processed/model_data_congestion.pkl", "rb") as f:
    data = pickle.load(f)

train, val, test = data["train"], data["val"], data["test"]
feature_cols, target = data["feature_cols"], data["target"]
print(f"Training Random Forest classifier on: {target}")

X_train, X_val, X_test, y_train, y_val, y_test, scaler = prepare_model_data(
    train, val, test, feature_cols, target
)

# Selection rule (stated in advance): validation MACRO-F1. Test is scored once.
print("Model selection metric (validation): MACRO-F1")

n_grid = [100, 200]
depth_grid = [10, 15, None]
weight_grid = [None, "balanced"]

print("\n=== Random Forest classifier — grid search (validation set) ===")
results = []
for n_est in n_grid:
    for depth in depth_grid:
        for cw in weight_grid:
            clf = RandomForestClassifier(
                n_estimators=n_est, max_depth=depth, class_weight=cw,
                random_state=42, n_jobs=-1,
            )
            clf.fit(X_train, y_train)

            train_f1 = f1_score(
                y_train, clf.predict(X_train), labels=CONGESTION_ORDER,
                average="macro", zero_division=0,
            )
            val_res = classification_metrics(
                y_val, clf.predict(X_val), CONGESTION_ORDER,
                label=f"n_est={n_est}, depth={depth}, class_weight={cw}, Val",
            )
            results.append({
                "n_estimators": n_est, "max_depth": depth, "class_weight": cw,
                "train_macro_f1": train_f1,
                "val_macro_f1": val_res["macro_f1"],
                "val_accuracy": val_res["accuracy"],
            })

# DISPLAY only (None becomes NaN in a DataFrame); selection uses the list.
print("\nAll configurations, sorted by validation macro-F1:")
print(pd.DataFrame(results).sort_values("val_macro_f1", ascending=False)
      .round(4).to_string(index=False))

best = max(results, key=lambda r: r["val_macro_f1"])
best_n, best_depth, best_cw = best["n_estimators"], best["max_depth"], best["class_weight"]
print(f"\nSelected: n_estimators={best_n}, max_depth={best_depth}, class_weight={best_cw} "
      f"(validation macro-F1: {best['val_macro_f1']:.4f})")

if best_depth == depth_grid[0]:
    print(f"NOTE: best depth ({best_depth}) is at the lower edge of the grid — "
          "consider trying shallower depths.")
if best_n == n_grid[-1]:
    print(f"NOTE: best n_estimators ({best_n}) is the largest tried — more trees may help slightly.")

# ============================================================
# Final model at the selected config — evaluated once on TEST
# ============================================================
print(f"\n=== Random Forest classifier (n_est={best_n}, depth={best_depth}, "
      f"class_weight={best_cw}, final) ===")
clf_final = RandomForestClassifier(
    n_estimators=best_n, max_depth=best_depth, class_weight=best_cw,
    random_state=42, n_jobs=-1,
)
clf_final.fit(X_train, y_train)

res = classification_metrics(
    y_test, clf_final.predict(X_test), CONGESTION_ORDER, label="Test (final)"
)
show_classification_report(res, CONGESTION_ORDER)

print(f"\nReference (test): persistence 0.6111; majority-class 0.1876; "
      f"Decision Tree 0.7449; PRD target >= 0.80")
print(f"This model:       macro-F1 {res['macro_f1']:.4f}")

importances = pd.Series(clf_final.feature_importances_, index=feature_cols).sort_values(ascending=False)
print("\nTop 10 feature importances:")
print(importances.head(10))