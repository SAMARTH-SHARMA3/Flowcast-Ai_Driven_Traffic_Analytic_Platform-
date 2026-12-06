"""Split-conformal interval methods and the pre-declared rule that chooses between them.

Why this exists: a single fixed half-width per road gave 99.8% coverage at quiet times and 68% at
the busiest fifth of windows (reports/interval_coverage_by_level.csv, "before"). Candidates below
let the width follow the predicted level.

Methods (each is calibrated on residuals y - prediction from VALIDATION rows only):
  fixed_road    half-width = per-road quantile of |residual|                  (the original)
  scaled_sqrt   half-width = per-road quantile of |residual| / sqrt(pred) , times sqrt(pred)
  scaled_lin    half-width = per-road quantile of |residual| / pred         , times pred
                (pred floored at the 10th percentile of calibration predictions, so quiet
                 windows do not divide by ~0)
  band          half-width = quantile of |residual| inside one of 5 bands of predicted level
                (global across roads; band edges = calibration quintiles of the prediction)

PRE-DECLARED SELECTION RULE (written before any candidate was run on the data):
  1. Split validation by time at the median target_timestamp: calibrate on the earlier half and
     evaluate on the later half. Test rows are never used for the choice.
  2. On the evaluation half, per method: overall coverage, and coverage inside 5 bands of predicted
     level (edges = quintiles of the calibration-half predictions, identical for every method).
     worst_dev = max over bands of |coverage - nominal|.
  3. A method qualifies if |overall coverage - nominal| <= 0.03.
  4. Pick the qualifying method with the smallest worst_dev. If it does not beat fixed_road's
     worst_dev by at least 0.02, keep fixed_road (the simpler method).
  5. Recalibrate the chosen method on ALL validation rows; score on test once.
Done separately for each quantity (GRU volume, XGBoost volume, travel time).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

METHODS = ("fixed_road", "scaled_sqrt", "scaled_lin", "band")
OVERALL_TOL, MIN_GAIN, N_BANDS = 0.03, 0.02, 5


def _q(values: np.ndarray, alpha: float) -> float:
    v = np.sort(values)
    n = len(v)
    return float(v[min(n, math.ceil((n + 1) * (1 - alpha))) - 1])


def fit(method: str, pred: np.ndarray, y: np.ndarray, road: np.ndarray, alpha: float):
    """Calibrate on (pred, y, road); return half(pred, road) -> array of half-widths."""
    res = np.abs(y - pred)
    floor = float(np.percentile(pred, 10))
    if method == "fixed_road":
        q = {r: _q(res[road == r], alpha) for r in np.unique(road)}
        return lambda p, rd: pd.Series(rd).map(q).to_numpy(dtype=float)
    if method in ("scaled_sqrt", "scaled_lin"):
        s = (lambda p: np.sqrt(np.maximum(p, floor))) if method == "scaled_sqrt" else (lambda p: np.maximum(p, floor))
        z = res / s(pred)
        q = {r: _q(z[road == r], alpha) for r in np.unique(road)}
        return lambda p, rd: pd.Series(rd).map(q).to_numpy(dtype=float) * s(p)
    if method == "band":
        edges = np.quantile(pred, np.linspace(0, 1, N_BANDS + 1)[1:-1])
        b = np.searchsorted(edges, pred, side="right")
        q = np.array([_q(res[b == k], alpha) for k in range(N_BANDS)])
        return lambda p, rd: q[np.searchsorted(edges, p, side="right")]
    raise ValueError(method)


def band_coverage(pred, y, lo, hi, edges) -> list[float]:
    b = np.searchsorted(edges, pred, side="right")
    hit = (y >= lo) & (y <= hi)
    return [float(hit[b == k].mean()) if (b == k).any() else float("nan") for k in range(N_BANDS)]


def select(val: pd.DataFrame, pred_col: str, y_col: str, alpha: float) -> tuple[str, pd.DataFrame]:
    """Apply the pre-declared rule; return the chosen method and the comparison table."""
    v = val.dropna(subset=[pred_col, y_col]).sort_values("target_timestamp")
    cut = v["target_timestamp"].median()
    a, b = v[v["target_timestamp"] <= cut], v[v["target_timestamp"] > cut]
    edges = np.quantile(a[pred_col], np.linspace(0, 1, N_BANDS + 1)[1:-1])
    nominal, rows = 1 - alpha, []
    for m in METHODS:
        half = fit(m, a[pred_col].to_numpy(), a[y_col].to_numpy(), a["road_id"].to_numpy(), alpha)
        h = half(b[pred_col].to_numpy(), b["road_id"].to_numpy())
        p, y = b[pred_col].to_numpy(), b[y_col].to_numpy()
        lo, hi = np.maximum(p - h, 0), p + h
        bc = band_coverage(p, y, lo, hi, edges)
        overall = float(((y >= lo) & (y <= hi)).mean())
        rows.append(dict(quantity=pred_col, method=m, overall=overall, mean_width=float((hi - lo).mean()),
                         worst_dev=float(np.nanmax(np.abs(np.array(bc) - nominal))),
                         **{f"band{k + 1}": bc[k] for k in range(N_BANDS)}))
    t = pd.DataFrame(rows)
    t["qualifies"] = (t["overall"] - nominal).abs() <= OVERALL_TOL
    ok = t[t["qualifies"]]
    base = float(t.loc[t["method"] == "fixed_road", "worst_dev"].iloc[0])
    chosen = "fixed_road"
    if len(ok):
        best = ok.loc[ok["worst_dev"].idxmin()]
        if base - float(best["worst_dev"]) >= MIN_GAIN:
            chosen = str(best["method"])
    t["chosen"] = t["method"] == chosen
    return chosen, t


def apply(test: pd.DataFrame, val: pd.DataFrame, pred_col: str, y_col: str, alpha: float,
          method: str) -> pd.DataFrame:
    v = val.dropna(subset=[pred_col, y_col])
    half = fit(method, v[pred_col].to_numpy(), v[y_col].to_numpy(), v["road_id"].to_numpy(), alpha)
    assert set(test["road_id"]) <= set(v["road_id"]), f"{pred_col}: a test road has no validation residuals"
    h = half(test[pred_col].to_numpy(), test["road_id"].to_numpy())
    test[f"{pred_col}_lo"] = np.maximum(test[pred_col].to_numpy() - h, 0)
    test[f"{pred_col}_hi"] = test[pred_col].to_numpy() + h
    return test


def level_table(test: pd.DataFrame, pairs: list[tuple[str, str]], methods: dict, alpha: float) -> pd.DataFrame:
    """Test coverage and width inside quintile bands of each prediction (the dashboard shows this)."""
    rows = []
    for pred, y in pairs:
        p = test[pred].to_numpy()
        edges = np.quantile(p, np.linspace(0, 1, N_BANDS + 1)[1:-1])
        b = np.searchsorted(edges, p, side="right")
        lo, hi = test[f"{pred}_lo"].to_numpy(), test[f"{pred}_hi"].to_numpy()
        hit = (test[y].to_numpy() >= lo) & (test[y].to_numpy() <= hi)
        for k in range(N_BANDS):
            m = b == k
            rows.append(dict(quantity=pred, method=methods[pred], band=k + 1, pred_from=float(p[m].min()),
                             pred_to=float(p[m].max()), n=int(m.sum()), nominal=1 - alpha,
                             coverage=float(hit[m].mean()), mean_width=float((hi - lo)[m].mean())))
    return pd.DataFrame(rows)