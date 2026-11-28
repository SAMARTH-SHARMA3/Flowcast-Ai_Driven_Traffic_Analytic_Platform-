"""
Accident-risk classifiers for target_accident_next (binary, ~1% positive).

Models: Logistic Regression, Decision Tree, Random Forest, XGBoost.
Selection (per model): highest validation ROC-AUC. Threshold (for precision/recall):
the one maximising F1 on VALIDATION. Test is scored once per model.

Usage:
    python src/train_accident_clf.py
"""

import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, confusion_matrix, precision_recall_curve,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from ml_models import prepare_model_data, logger

with open("data/processed/model_data_accident.pkl", "rb") as f:
    data = pickle.load(f)

train, val, test = data["train"], data["val"], data["test"]
feature_cols, target = data["feature_cols"], data["target"]
print(f"Training accident-risk classifiers on: {target}")

X_train, X_val, X_test, y_train, y_val, y_test, scaler = prepare_model_data(
    train, val, test, feature_cols, target
)
# Arrow-backed arrays -> plain int numpy arrays
y_train, y_val, y_test = (np.asarray(y).astype(int) for y in (y_train, y_val, y_test))

for name, y in (("train", y_train), ("val", y_val), ("test", y_test)):
    print(f"{name}: {len(y)} rows, {y.sum()} positives ({y.mean()*100:.2f}%)")

n_pos, n_neg = int(y_train.sum()), int((y_train == 0).sum())
print("Model selection metric (validation): ROC-AUC")

# ------------------------------------------------------------
def best_f1_threshold(y, scores):
    p, r, t = precision_recall_curve(y, scores)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return t[int(np.argmax(f1))]

summary = []

def report(name, cfg, model):
    """Score val/test with a fitted model; threshold chosen on validation."""
    s_val = model.predict_proba(X_val)[:, 1]
    s_test = model.predict_proba(X_test)[:, 1]
    thr = best_f1_threshold(y_val, s_val)
    pred = (s_test >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    row = {
        "model": name, "config": cfg,
        "val_auc": roc_auc_score(y_val, s_val),
        "test_auc": roc_auc_score(y_test, s_test),
        "test_pr_auc": average_precision_score(y_test, s_test),
        "threshold": thr,
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "TP": tp, "FP": fp, "FN": fn,
    }
    summary.append(row)
    print(f"\n{name} ({cfg}) — TEST ROC-AUC {row['test_auc']:.4f}, PR-AUC {row['test_pr_auc']:.4f}; "
          f"at val-chosen threshold {thr:.3f}: precision {row['precision']:.3f}, "
          f"recall {row['recall']:.3f} (TP {tp}, FP {fp}, FN {fn})")

def grid(name, make, configs):
    """Fit each config, keep the best by validation ROC-AUC."""
    print(f"\n=== {name} — grid search (validation set) ===")
    best = None
    for cfg in configs:
        m = make(**cfg)
        m.fit(X_train, y_train)
        auc = roc_auc_score(y_val, m.predict_proba(X_val)[:, 1])
        print(f"  {cfg} -> val ROC-AUC {auc:.4f}")
        if best is None or auc > best[0]:
            best = (auc, cfg, m)
    print(f"Selected: {best[1]} (val ROC-AUC {best[0]:.4f})")
    report(name, best[1], best[2])

# ---- Baselines (no fitting) ----
print(f"\nMajority / constant score: test ROC-AUC 0.5000 by definition")
if "accident_count" in test.columns and len(test) == len(y_test):
    cur = (np.asarray(test["accident_count"]) > 0).astype(int)
    print(f"Persistence (current accident_count as the score): test ROC-AUC "
          f"{roc_auc_score(y_test, cur):.4f}, recall {recall_score(y_test, cur, zero_division=0):.3f}")

# ---- Models ----
grid("Logistic Regression",
     lambda C: LogisticRegression(C=C, class_weight="balanced", max_iter=2000),
     [{"C": c} for c in (0.1, 1, 10)])

grid("Decision Tree",
     lambda max_depth: DecisionTreeClassifier(
         max_depth=max_depth, min_samples_leaf=50, class_weight="balanced", random_state=42),
     [{"max_depth": d} for d in (3, 5, 8)])

grid("Random Forest",
     lambda max_depth: RandomForestClassifier(
         n_estimators=200, max_depth=max_depth, min_samples_leaf=20,
         class_weight="balanced_subsample", random_state=42, n_jobs=-1),
     [{"max_depth": d} for d in (8, 12)])

# XGBoost: early stopping on validation AUC, scale_pos_weight = neg/pos
print("\n=== XGBoost — grid search (validation set) ===")
best = None
for depth in (3, 5):
    m = XGBClassifier(
        n_estimators=2000, max_depth=depth, learning_rate=0.05,
        scale_pos_weight=n_neg / max(n_pos, 1), eval_metric="auc",
        early_stopping_rounds=50, tree_method="hist", random_state=42, n_jobs=-1,
    )
    m.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    auc = roc_auc_score(y_val, m.predict_proba(X_val)[:, 1])
    print(f"  depth={depth}, trees={m.best_iteration + 1} -> val ROC-AUC {auc:.4f}")
    if best is None or auc > best[0]:
        best = (auc, {"max_depth": depth, "trees": m.best_iteration + 1}, m)
print(f"Selected: {best[1]} (val ROC-AUC {best[0]:.4f})")
report("XGBoost", best[1], best[2])

# ---- Summary ----
print("\n=== Accident-risk summary (test) ===")
print(pd.DataFrame(summary).drop(columns=["config"]).round(4).to_string(index=False))
print("\nPRD target: ROC-AUC >= 0.75")