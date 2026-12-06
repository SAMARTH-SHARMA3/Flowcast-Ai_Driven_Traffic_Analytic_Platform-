"""Diagnostic: is the split-conformal interval equally reliable at quiet and busy times?

Reads data/dashboard/predictions_test.parquet (written by build_dashboard_data.py). Read-only: it
changes no model, interval or dashboard file; it writes reports/interval_coverage_by_level.csv.

Question: the intervals have one fixed half-width per road, so coverage should be ~90% on average
(it is), but may be too high at quiet hours and too low at peaks. We measure coverage and width
inside bands of PREDICTED volume (known at forecast time, so a usable basis for any fix), per model.
Bands = quintiles of predicted volume over the test rows. Uncertainty on each coverage figure comes
from a day-block bootstrap (whole days resampled), because neighbouring windows are correlated.

Run (from flowcast/):   python src/check_interval_coverage.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "dashboard" / "predictions_test.parquet"
OUT = ROOT / "reports" / "interval_coverage_by_level.csv"
NOMINAL, N_BOOT, SEED, FLAG = 0.90, 1000, 0, 0.05   # flag a band if coverage is >5 points off


def block_ci(hit: np.ndarray, day: np.ndarray, rng) -> tuple[float, float]:
    days = np.unique(day)
    s = {d: hit[day == d].sum() for d in days}
    n = {d: (day == d).sum() for d in days}
    cs = np.array([s[d] for d in days]); cn = np.array([n[d] for d in days])
    idx = rng.integers(0, len(days), (N_BOOT, len(days)))
    cov = cs[idx].sum(1) / cn[idx].sum(1)
    return float(np.percentile(cov, 2.5)), float(np.percentile(cov, 97.5))


def main() -> int:
    if not SRC.exists():
        print(f"Missing {SRC}. Run build_dashboard_data.py first."); return 1
    d = pd.read_parquet(SRC)
    d = d[d["y_volume"].notna()].copy()
    d["day"] = d["target_timestamp"].dt.normalize().astype("int64").to_numpy()
    rng = np.random.default_rng(SEED)
    rows = []
    for model in ("gru", "xgb"):
        p, lo, hi = d[f"pred_volume_{model}"], d[f"pred_volume_{model}_lo"], d[f"pred_volume_{model}_hi"]
        hit = ((d["y_volume"] >= lo) & (d["y_volume"] <= hi)).to_numpy()
        band = pd.qcut(p, 5, labels=False, duplicates="drop")
        print(f"\n{model.upper()}  overall coverage {hit.mean():.3f}  (nominal {NOMINAL:.2f}, n={len(d):,})")
        print(f"{'band':<5}{'pred volume':<16}{'n':>7}{'coverage':>10}{'95% CI':>16}{'mean width':>12}{'width/pred':>12}  flag")
        for b in sorted(band.dropna().unique()):
            m = (band == b).to_numpy()
            ci = block_ci(hit[m], d["day"].to_numpy()[m], rng)
            width = (hi - lo)[m]
            rel = float((width / p[m].clip(lower=1)).mean())
            cov = float(hit[m].mean())
            flag = "OVER-covered" if cov > NOMINAL + FLAG else ("UNDER-covered" if cov < NOMINAL - FLAG else "ok")
            rows.append(dict(model=model, band=int(b) + 1, pred_lo=float(p[m].min()), pred_hi=float(p[m].max()),
                             n=int(m.sum()), coverage=cov, ci_lo=ci[0], ci_hi=ci[1],
                             mean_width=float(width.mean()), width_over_pred=rel, flag=flag))
            print(f"{int(b)+1:<5}{p[m].min():>6.0f}-{p[m].max():<8.0f}{m.sum():>7,}{cov:>10.3f}"
                  f"{'[%.3f, %.3f]' % ci:>16}{width.mean():>12.1f}{rel:>12.2f}  {flag}")
    out = pd.DataFrame(rows); OUT.parent.mkdir(exist_ok=True); out.to_csv(OUT, index=False)
    spread = out.groupby("model")["coverage"].agg(lambda s: s.max() - s.min())
    print("\nCoverage spread between the best and worst band (points):", {k: round(v * 100, 1) for k, v in spread.items()})
    print(f"Wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())