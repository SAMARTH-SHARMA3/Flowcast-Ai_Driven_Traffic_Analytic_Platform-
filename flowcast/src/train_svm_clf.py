"""
SVM baselines for target_congestion_next (4-class).

  - Linear SVM (LinearSVC) on the full training set.
  - RBF SVM (SVC) on a stratified subsample of the training set only —
    kernel SVMs scale ~O(n^2), so the full 122k rows are impractical.

Usage:
    python src/train_svm_clf.py                    # both, RBF on 20,000 rows (reported result)
    python src/train_svm_clf.py --skip-linear      # RBF only (linear result already known)
    python src/train_svm_clf.py --n-sub 10000      # smaller, faster RBF subsample

Loads pre-split data from data/processed/model_data_congestion.pkl
(produced by ml_models.py).
"""

import argparse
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

parser = argparse.ArgumentParser()
parser.add_argument("--n-sub", type=int, default=20000,
                    help="Rows in the stratified training subsample for the RBF SVM")
parser.add_argument("--skip-linear", action="store_true",
                    help="Skip the linear SVM and run only the RBF SVM")
args = parser.parse_args()

with open("data/processed/model_data_congestion.pkl", "rb") as f:
    data = pickle.load(f)

train, val, test = data["train"], data["val"], data["test"]
feature_cols, target = data["feature_cols"], data["target"]
print(f"Training SVM classifiers on: {target}")

X_train, X_val, X_test, y_train, y_val, y_test, scaler = prepare_model_data(
    train, val, test, feature_cols, target
)

# prepare_model_data returns pandas Arrow-backed string arrays; sklearn's
# indexing (train_test_split) needs plain NumPy arrays.
y_train, y_val, y_test = np.asarray(y_train), np.asarray(y_val), np.asarray(y_test)

# SVMs are distance-based, so the scaling done in prepare_model_data
# (fit on train only) matters here.
print("Model selection metric (validation): MACRO-F1")

weight_grid = [None, "balanced"]
# Linear SVM: C barely matters (val macro-F1 0.7042-0.7049 over C = 0.1-10).
LINEAR_C_GRID = [0.1, 1, 10]
# RBF SVM: C matters a lot (C = 10 overfits; the best C is mid-grid), so the
# grid is wider and bracketed on both sides.
RBF_C_GRID = [0.1, 0.3, 1, 3, 10]


def run_family(name, make_model, X_fit, y_fit, c_grid):
    """Grid over C x class_weight on VALIDATION macro-F1; the best config's
    fitted model is scored once on TEST. Returns (best_config, model, test_result)."""
    print(f"\n=== {name} — grid search (validation set) ===")
    results = []
    best = None  # (val_macro_f1, config, fitted model)
    for C in c_grid:
        for cw in weight_grid:
            print(f"  fitting C={C}, class_weight={cw} ...", flush=True)
            t0 = time.perf_counter()
            clf = make_model(C, cw)
            clf.fit(X_fit, y_fit)
            secs = time.perf_counter() - t0

            # Train macro-F1 is logged next to validation so overfitting is visible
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
            # Strict ">" keeps the first of any tied configs
            if best is None or val_res["macro_f1"] > best[0]:
                best = (val_res["macro_f1"], {"C": C, "class_weight": cw}, clf)

    # DataFrame is for DISPLAY only (None becomes NaN); selection used the loop above
    print(f"\nAll {name} configurations, sorted by validation macro-F1:")
    print(pd.DataFrame(results).sort_values("val_macro_f1", ascending=False)
          .round(4).to_string(index=False))

    best_f1, best_cfg, best_clf = best
    print(f"\nSelected ({name}): C={best_cfg['C']}, class_weight={best_cfg['class_weight']} "
          f"(validation macro-F1: {best_f1:.4f})")
    if len(c_grid) > 1 and best_cfg["C"] in (c_grid[0], c_grid[-1]):
        print(f"NOTE: best C ({best_cfg['C']}) is at an edge of the grid {c_grid} — "
              "check whether the validation scores above are flat before widening.")

    # The fitted model from the grid is deterministic (fixed seed), so it is
    # scored directly instead of refitting. TEST is touched exactly once.
    res = classification_metrics(
        y_test, best_clf.predict(X_test), CONGESTION_ORDER, label=f"{name} — Test (final)"
    )
    show_classification_report(res, CONGESTION_ORDER)
    return best_cfg, best_clf, res


# ---------- Linear SVM: full training set ----------
res_lin = None
if not args.skip_linear:
    best_lin, lin_final, res_lin = run_family(
        "Linear SVM (full train)",
        lambda C, cw: LinearSVC(C=C, class_weight=cw, dual=False, max_iter=5000, random_state=42),
        X_train, y_train, LINEAR_C_GRID,
    )

    # Linear coefficients (features are scaled, so magnitudes are comparable):
    # mean absolute weight across the four one-vs-rest classifiers.
    coef_imp = pd.Series(np.abs(lin_final.coef_).mean(axis=0), index=feature_cols).sort_values(ascending=False)
    print("\nLinear SVM — top 10 features by mean |coefficient|:")
    print(coef_imp.head(10))

# ---------- RBF SVM: stratified subsample of TRAIN only ----------
X_sub, _, y_sub, _ = train_test_split(
    X_train, y_train, train_size=args.n_sub, stratify=y_train, random_state=42
)
print(f"\nRBF SVM trains on a stratified subsample: {len(y_sub)} of {len(y_train)} training rows")
print("Subsample class counts:", {k: int(v) for k, v in zip(*np.unique(y_sub, return_counts=True))})

best_rbf, rbf_final, res_rbf = run_family(
    f"RBF SVM ({args.n_sub} subsample)",
    lambda C, cw: SVC(C=C, kernel="rbf", gamma="scale", class_weight=cw, random_state=42),
    X_sub, y_sub, RBF_C_GRID,
)

print(f"\nReference (test): persistence 0.6111; majority-class 0.1876; "
      f"Decision Tree 0.7449; Random Forest 0.7520; XGBoost 0.7555; "
      f"forecast-then-band (XGBoost) 0.7568; PRD target >= 0.80")
if res_lin is not None:
    print(f"Linear SVM:       macro-F1 {res_lin['macro_f1']:.4f}")
else:
    print("Linear SVM:       macro-F1 0.7210 (from the earlier full run; skipped here)")
print(f"RBF SVM:          macro-F1 {res_rbf['macro_f1']:.4f}")