"""
SVM baselines for target_congestion_next (4-class).

  - Linear SVM (LinearSVC) on the full training set.
  - RBF SVM (SVC) on a stratified subsample of the training set only —
    kernel SVMs scale ~O(n^2), so the full 122k rows are impractical.

Usage:
    python src/train_svm_clf.py
"""

import pickle
import time
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC, SVC

from ml_models import (
    prepare_model_data, classification_metrics, show_classification_report,
    CONGESTION_ORDER, logger,
)

with open("data/processed/model_data_congestion.pkl", "rb") as f:
    data = pickle.load(f)

train, val, test = data["train"], data["val"], data["test"]
feature_cols, target = data["feature_cols"], data["target"]
print(f"Training SVM classifiers on: {target}")

X_train, X_val, X_test, y_train, y_val, y_test, scaler = prepare_model_data(
    train, val, test, feature_cols, target
)

# SVMs are distance-based, so the scaling done in prepare_model_data
# (fit on train only) matters here.
print("Model selection metric (validation): MACRO-F1")

C_grid = [0.1, 1, 10]
weight_grid = [None, "balanced"]
N_SUB = 20000

def run_family(name, make_model, X_fit, y_fit):
    """Grid over C x class_weight on validation; returns (best_config, fitted_final)."""
    print(f"\n=== {name} — grid search (validation set) ===")
    results = []
    for C in C_grid:
        for cw in weight_grid:
            t0 = time.perf_counter()
            clf = make_model(C, cw)
            clf.fit(X_fit, y_fit)
            secs = time.perf_counter() - t0

            train_f1 = f1_score(
                y_fit, clf.predict(X_fit), labels=CONGESTION_ORDER,
                average="macro", zero_division=0,
            )
            val_res = classification_metrics(
                y_val, clf.predict(X_val), CONGESTION_ORDER,
                label=f"{name}: C={C}, class_weight={cw}, Val ({secs:.0f}s)",
            )
            results.append({
                "C": C, "class_weight": cw, "train_macro_f1": train_f1,
                "val_macro_f1": val_res["macro_f1"],
                "val_accuracy": val_res["accuracy"], "fit_seconds": secs,
            })

    print(f"\nAll {name} configurations, sorted by validation macro-F1:")
    print(pd.DataFrame(results).sort_values("val_macro_f1", ascending=False)
          .round(4).to_string(index=False))

    best = max(results, key=lambda r: r["val_macro_f1"])
    print(f"\nSelected ({name}): C={best['C']}, class_weight={best['class_weight']} "
          f"(validation macro-F1: {best['val_macro_f1']:.4f})")
    if best["C"] in (C_grid[0], C_grid[-1]):
        print(f"NOTE: best C ({best['C']}) is at an edge of the grid — consider widening it.")

    # Final: refit at the selected config, score on TEST once
    clf_final = make_model(best["C"], best["class_weight"])
    clf_final.fit(X_fit, y_fit)
    res = classification_metrics(
        y_test, clf_final.predict(X_test), CONGESTION_ORDER, label=f"{name} — Test (final)"
    )
    show_classification_report(res, CONGESTION_ORDER)
    return best, clf_final, res

# ---------- Linear SVM: full training set ----------
best_lin, lin_final, res_lin = run_family(
    "Linear SVM (full train)",
    lambda C, cw: LinearSVC(C=C, class_weight=cw, dual=False, max_iter=5000, random_state=42),
    X_train, y_train,
)

# Linear coefficients (features are scaled, so magnitudes are comparable):
# mean absolute weight across the four one-vs-rest classifiers.
coef_imp = pd.Series(np.abs(lin_final.coef_).mean(axis=0), index=feature_cols).sort_values(ascending=False)
print("\nLinear SVM — top 10 features by mean |coefficient|:")
print(coef_imp.head(10))

# ---------- RBF SVM: stratified subsample of TRAIN only ----------
X_sub, _, y_sub, _ = train_test_split(
    X_train, y_train, train_size=N_SUB, stratify=y_train, random_state=42
)
print(f"\nRBF SVM trains on a stratified subsample: {len(y_sub)} of {len(y_train)} training rows")
print("Subsample class counts:", dict(zip(*np.unique(y_sub, return_counts=True))))

best_rbf, rbf_final, res_rbf = run_family(
    f"RBF SVM ({N_SUB} subsample)",
    lambda C, cw: SVC(C=C, kernel="rbf", gamma="scale", class_weight=cw, random_state=42),
    X_sub, y_sub,
)

print(f"\nReference (test): persistence 0.6111; majority-class 0.1876; "
      f"Decision Tree 0.7449; Random Forest 0.7520; XGBoost 0.7555; PRD target >= 0.80")
print(f"Linear SVM:       macro-F1 {res_lin['macro_f1']:.4f}")
print(f"RBF SVM:          macro-F1 {res_rbf['macro_f1']:.4f}")