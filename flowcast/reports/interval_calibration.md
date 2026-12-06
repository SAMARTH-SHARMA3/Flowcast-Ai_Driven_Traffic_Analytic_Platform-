# Interval calibration by forecast level (M7)

## 1. Problem
The first dashboard build sized each 90% prediction interval with one fixed half-width per road
(split-conformal, calibrated on validation). Overall coverage on the test period was fine
(GRU 0.893, XGBoost 0.898), but `src/check_interval_coverage.py` showed it was very uneven by forecast level.
Bands are fifths of the 26,502 test windows, ordered by predicted volume. Nominal coverage is 0.90.

| Band (GRU predicted volume) | Coverage (95% CI, day-block bootstrap) | Mean width | Width / forecast |
|---|---|---|---|
| 38-183 | 0.998 [0.996, 1.000] | 158.8 | 1.16 |
| 183-295 | 0.991 [0.986, 0.995] | 184.8 | 0.81 |
| 295-463 | 0.945 [0.939, 0.951] | 169.7 | 0.46 |
| 463-680 | 0.845 [0.835, 0.854] | 179.0 | 0.32 |
| 680-1657 | 0.683 [0.656, 0.710] | 191.7 | 0.22 |

XGBoost showed the same shape (0.999 down to 0.705). The intervals were wasteful at quiet times and
missed roughly one busy window in three at peaks, which is where the interval matters most.

## 2. Candidate methods and the rule (fixed before running them)
Methods, all calibrated on validation residuals only (`src/conformal.py`): fixed per-road width (original);
width proportional to sqrt(forecast); width proportional to forecast (floored at the 10th percentile of
calibration forecasts); a separate width for each of 5 forecast-level bands (global across roads).

Rule: split validation by time; calibrate on the earlier half and evaluate on the later half. A method
qualifies if overall coverage is within 3 points of 90%. Choose the qualifying method with the smallest
worst-band deviation; keep the fixed width unless the winner improves its worst-band deviation by at least
2 points. Recalibrate on all validation rows, score test once. Applied separately per quantity.

## 3. Selection result (validation, later half)
| Quantity | fixed_road | scaled_sqrt | scaled_lin | band | Chosen |
|---|---|---|---|---|---|
| GRU volume (worst-band deviation) | 0.197 | 0.119 | 0.035 | 0.045 | scaled_lin |
| XGBoost volume | 0.204 | 0.123 | 0.032 | 0.032 | band |
| Travel time | 0.322 | 0.306 | 0.280 | 0.028 | band |

For XGBoost volume, scaled_lin and band tied at 0.032 to three decimals; the build picked band. Travel time
had the same problem (worst band 32 points off) and the band method was the only one that removed it.

## 4. Result on the test period (scored once)
| Band | GRU volume coverage | Mean width | XGBoost volume coverage |
|---|---|---|---|
| 1 | 0.898 | 55.6 | 0.911 |
| 2 | 0.891 | 83.0 | 0.902 |
| 3 | 0.897 | 134.6 | 0.904 |
| 4 | 0.912 | 202.1 | 0.914 |
| 5 | 0.909 | 323.2 | 0.888 |

Overall coverage: GRU 0.902, XGBoost 0.904, travel time 0.904. Spread between best and worst band: GRU 2.1
points, XGBoost 2.6 points (was about 30). Mean GRU width fell from about 177 to 159.7 while coverage improved.
Travel time by level (test): 0.909, 0.910, 0.895, 0.914, 0.894.

## 5. Limitations
- Per-road coverage for travel time ranges from 0.807 to 0.961. The band method is global across roads, so
  some roads are under-covered by up to about 9 points. Volume per-road ranges: GRU 0.881-0.928,
  XGBoost 0.868-0.930. Not yet addressed.
- Calibration uses an earlier period (to 9 May) and is scored on a later one. Coverage is measured on test,
  not guaranteed, because time series are not exchangeable. Residual drift would show up as under-coverage.
- Bands come from the quintiles of forecasts, so the finest level resolution is a fifth of the data.

## 6. Reproduction
`python src/build_dashboard_data.py` (prints the selection and test coverage by level; writes
`reports/conformal_selection.csv` and `data/dashboard/coverage_by_level.csv`), then
`python src/check_interval_coverage.py` (writes `reports/interval_coverage_by_level.csv`, the "after" table).
The "before" table above exists only in this document; it was produced by the earlier fixed-width build.