# FlowCast — AI-Driven Traffic Analytics Platform

An AI-driven traffic analytics platform that predicts traffic volume,
congestion, travel time, and accident risk using sensor, weather, and
calendar data — helping city traffic authorities make proactive traffic
management decisions.

Built on the Northline Corridor dataset: 25 road segments, 30-minute
sensor windows, January–May 2025 (~178K raw traffic readings).

---

## Pipeline Status

| Module | Description | Status |
|---|---|---|
| M1 | Ingestion & Validation | ✅ Complete |
| M2 | Cleaning & Merging | ✅ Complete |
| M3 | Feature Engineering | ✅ Complete |
| M4 | EDA & Reporting | ✅ Complete |
| M5 | Classical ML Engine | ✅ Complete |
| M6 | Deep Learning (GRU) | ✅ Complete (volume GRU beats XGBoost; multi-task congestion head built, target not met) |
| M7 | Dashboard | ⏳ Not started |

### PRD target scoreboard (M5, test set)

| Target | PRD target | Best result | Status |
|---|---|---|---|
| Volume (MAPE) | ≤ 12% | 9.98% (XGBoost) | ✅ Met |
| Congestion (macro-F1) | ≥ 0.80 | 0.7657 ± 0.0015 (multi-task GRU volume output, banded) and 0.7636 ± 0.0027 (single-task GRU, banded); 0.7560 ± 0.0025 multi-task class head; 0.7520 best classical classifier | ❌ Not met |
| Accident risk (ROC-AUC) | ≥ 0.75 | 0.6288 (XGBoost) | ❌ Not met |
| Travel time (RMSE) | none set | 1.09 (XGBoost) | n/a |
| DL vs ML, volume RMSE | below best classical (61.99) | 57.36 ± 0.86 (GRU, 5 seeds; all 5 below 61.99) | ✅ Met |

The two misses are analysed, with evidence, in
[`reports/model_selection.md`](reports/model_selection.md) (M5) and
[`reports/dl_benchmark.md`](reports/dl_benchmark.md) (M6), and in the
sections below.

---

## Getting Started

### Prerequisites
- Python 3.13 (all results were produced on 3.13.9; `requirements.txt`
  is pinned from that environment). `pyarrow==21.0.0` failed to build on
  Python 3.15, which has no prebuilt wheel, so use 3.13.
- pip
- Deep learning uses PyTorch (CPU build is enough; no GPU is used). It is
  listed in `requirements.txt`; if pip cannot find the pinned CPU build, install
  PyTorch following pytorch.org for your platform and keep the other pins.

### Setup
```bash
git clone https://github.com/SAMARTH-SHARMA3/Flowcast-Ai_Driven_Traffic_Analytic_Platform-.git
cd Flowcast-Ai_Driven_Traffic_Analytic_Platform-/flowcast
python -m venv .venv
pip install -r requirements.txt
```
Activate the environment first:
- Windows (PowerShell): `.venv\Scripts\Activate.ps1`
- macOS / Linux: `source .venv/bin/activate`

(then run `pip install -r requirements.txt`).

### Running the pipeline
One command reruns everything, in order (data → models → CV → export):
```bash
python run_pipeline.py
```
Useful options:
```bash
python run_pipeline.py --list                  # show stages
python run_pipeline.py --dry-run               # print commands only
python run_pipeline.py --group export          # data | volume | travel_time | congestion | accident | cv | export
python run_pipeline.py --from train_xgb_vol    # resume from a stage
python run_pipeline.py --only clean features
python run_pipeline.py --keep-going            # do not stop at the first failure
python run_pipeline.py --group dl              # M6: window check, 5 seeds, congestion banding, export
python run_pipeline.py --include-search        # also rerun the ~3 h GRU hyperparameter search
```
The plain `python run_pipeline.py` runs M1–M5 and the M6 final-model stages
(about 65 minutes for M1–M5, plus about 2 hours for the five GRU seeds). The
hyperparameter search is optional because it takes about 3 hours; finished GRU
runs are skipped, so delete the matching `reports/dl_run_*.json` files to force
retraining.
Each stage runs as its own process with the same Python interpreter, and
all output is appended to `reports/pipeline_run.log`. A failed stage stops
the run and prints the exact `--from` command to resume.

Individual stages can still be run by hand, for example:
```bash
python src/ingest.py     # M1: load and validate the 3 raw source tables
python src/clean.py      # M2: clean, merge, save the analysis-ready dataset
```
Running `clean.py` produces `data/processed/flowcast_clean.parquet` —
the single merged, cleaned table (176,701 rows, 33 columns) that all
later stages (feature engineering, modeling, dashboard) consume.

### Data
Raw source files (not all committed for size reasons — check
`data/raw/` and `docs/FlowCast_Data_Dictionary.docx` for full column
definitions):
- `traffic_sensor_log.csv` — 25 road segments × 30-min windows, ~178K rows
- `weather_observations.csv` — 3 stations × hourly readings
- `calendar_events.csv` — 1 row per date, holiday/event/roadwork flags

---

## Project Structure

![FlowCast project structure](data/docs/images/project_structure_tree.png)

The image above predates M5's classification, CV and export work. Added
since:
```
run_pipeline.py                      one-command rerun
src/train_decision_tree_clf.py       congestion classifiers
src/train_random_forest_clf.py
src/train_xgboost_clf.py
src/train_svm_clf.py                 linear + RBF SVM
src/baseline_forecast_then_band.py   forecast volume, then band to congestion
src/train_accident_clf.py            accident-risk classifiers
src/cv_stability.py                  forward-chaining time-series CV
src/export_models.py                 fits winners, saves + reload-checks them
models/<task>_model.joblib           model + scaler + feature list
models/<task>_model_card.md          per-model card
reports/model_selection.md           M5 results and selection write-up
src/sequences.py                     M6 gap-aware window builder + alignment checks
src/dl_model.py                      GRU/LSTM volume forecaster (training, early stopping)
src/dl_search.py                     staged hyperparameter search (validation only)
src/dl_seeds.py                      five-seed evaluation of the selected config
src/dl_congestion_band.py            congestion macro-F1 from the banded GRU forecast
src/export_dl_model.py               exports models/volume_gru_model.pt + model card
src/dl_multitask.py                  multi-task GRU: volume + congestion head (sanity, search, select, seeds, summary)
reports/dl_benchmark.md              M6 results, search table, classical-vs-deep benchmark
reports/pipeline_run.log             output of the last run_pipeline.py run
```

---

## M1 — Data Ingestion & Validation

**Code:** `src/ingest.py` implements three loader functions —
`load_calendar()`, `load_weather()`, `load_traffic()` — each performing
schema validation, type/date parsing, and flagging (not fixing) every
documented data-quality defect: duplicates, missing values, impossible
values, and label inconsistency. Fixing is deliberately deferred to
`src/clean.py` (M2), so validation and remediation remain independently
auditable.

**Verification:** Running `python src/ingest.py` standalone reproduces
the exact defect counts found manually during EDA (see
`notebooks/01_raw_data_profiling.ipynb`) — this agreement between
independent exploration and the automated pipeline is the evidence that
the validation logic is correct, not merely that it executes without
error.

**Findings:**
- 1,767 key-level duplicate rows (road_id + date + time) — sensor retries
- 4,387 / 4,382 / 4,383 missing traffic_volume / avg_speed / occupancy (~2.5% each)
- 241 negative traffic_volume, 237 avg_speed > 200km/h, 234 occupancy > 100%
- 26,883 (15.1%) blank congestion_level — by design, derived later from volume/capacity ratio
- weather_condition: 13 raw label variants collapsing to 4 real categories
- 167 missing temperature, 111 missing visibility readings
- Cross-file key consistency confirmed: 100% overlap between traffic's
  weather_station_id and weather's station_id (no orphaned keys)

---

## M2 — Data Cleaning & Merging

`src/clean.py` takes the three validated raw tables from M1 and fixes
every documented defect, producing one clean, merged, analysis-ready
table. The 9 steps run in a strict order, since each one assumes the
previous is already done — e.g. duplicates must be removed before
computing statistics, impossible values must be nulled before outlier
detection, and both tables' dates must be parsed before merging.

### 1. Deduplication
Sensor retries created duplicate rows sharing the same
`road_id + date + time`. Removed via `drop_duplicates(keep='first')` —
retries were treated as the same physical event logged twice, not
independent readings, so averaging wasn't used.
**Result:** 178,468 → 176,701 rows (1,767 removed).

### 2. Fixing Impossible Values
Negative `traffic_volume`, `avg_speed` > 200 km/h, and `occupancy` >
100% are physically impossible, not just statistically unusual. These
were set to `NaN` (not dropped as whole rows) so the rest of each row
stays usable, and so imputation (step 4) can treat them the same as
genuine missing data.
**Result:** 239 / 236 / 229 values nulled (traffic_volume / avg_speed / occupancy).

### 3. Statistical Outlier Handling
Outliers were detected using IQR bounds computed *within* each
congestion_level group rather than globally. An initial global-IQR pass
flagged 4,705 avg_speed outliers, 85% of which fell under Severe
congestion — meaning the naive approach was mostly flagging real
slow-traffic conditions as "wrong," not detecting sensor errors.
Grouped IQR (per congestion_level) reduced this to 527, concentrated in
Free-flow conditions, where an unusually slow reading is genuinely
suspicious.

**Decision:** outliers are flagged (`*_is_outlier` boolean columns) but
not nulled or imputed. This is a conservative choice — no real sensor
readings are altered or fabricated — and the flags remain available as
potential model features (an "anomalous reading" signal may itself be
predictive).

### 4. Imputation
Missing values (~2.5% each for traffic_volume, avg_speed, occupancy —
combining original sensor dropout and nulled impossible values) were
filled using grouped median imputation: median value for the same
road_id + hour + day_of_week combination, falling back to a global
median for any group with no valid values. This preserves realistic
time-of-day and road-specific traffic patterns instead of flattening
gaps to a single corridor-wide average.

### 5. Weather Label Harmonization
`weather_condition` had 13 raw variants (case differences, trailing
whitespace, alternate spellings like 'rainy'/'foggy') representing only
4 real categories. Normalized via lowercase + strip, then mapped to the
data dictionary's controlled vocabulary (Clear/Cloudy/Rain/Fog).
Overcast was folded into Cloudy, since it isn't one of the 4 documented
target categories.
**Result:** Clear 8,168 (75%) · Cloudy 2,202 (20%) · Rain 426 (4%) ·
Fog 76 (0.7%) — total matches raw row count exactly, confirming no
data loss.

### 6. Vehicle Type Distribution Parsing
`vehicle_type_dist` (a JSON string per row, e.g.
`{"2W":0.37,"Car":0.43,...}`) was parsed into 4 separate numeric
columns: `pct_2w`, `pct_car`, `pct_lcv`, `pct_hcv`.
**Result:** all 176,701 rows parsed successfully with zero failures.
Row-wise sums range 0.99–1.01 (mean 0.9999, median 1.0), confirming
valid distributions with only expected floating-point rounding.

### 7. Timestamp Alignment
Traffic (30-min grain) and weather (hourly grain) timestamps were
reconciled by flooring each traffic window's timestamp to its
containing hour (`weather_join_hour`). Both the `:00` and `:30` windows
within an hour correctly map to the same hourly weather reading, per
the data dictionary's specification. (Note: `weather_station_id` vs.
`station_id`, and the DD/MM/YYYY vs. YYYY-MM-DD date format difference,
were already resolved at the **ingestion** stage in `ingest.py` — each
loader parses dates into real `datetime` objects with an explicit
`format=` argument, so no format ambiguity remains by the time
cleaning/merging happens.)

### 8. Merging
Weather (joined on station_id + aligned hour) and calendar (joined on
date) were left-merged onto the traffic table, which remains the base
grain throughout.
**Result:** 176,701 rows before and after merge (no row loss or
duplication), with 0 unmatched weather keys and 0 unmatched calendar
keys — confirming full key alignment across all three source tables.

### 9. Deriving Congestion Level
The ~15% blank congestion_level values were filled using the
volume/capacity ratio formula from the data dictionary
(`V/C = traffic_volume / (road_capacity/2)`, banded into
Free-flow/Moderate/Heavy/Severe). Existing real labels were never
overwritten — only null values were filled.
**Result:** filled 26,624 values, leaving 0 missing.

**Final class distribution:** Free-flow 108,544 (61%) · Moderate 42,103
(24%) · Heavy 16,308 (9%) · Severe 9,746 (5.5%) — a meaningful class
imbalance to account for during classification modeling (M5).

### Schema Cleanup & Saving
After merging, two genuinely redundant columns were dropped in a final
`finalize_columns()` step:
- `station_id` — exact duplicate of `weather_station_id` after the merge
- `vehicle_type_dist` — raw JSON string, superseded by the parsed
  `pct_2w` / `pct_car` / `pct_lcv` / `pct_hcv` columns

All other derived columns (`hour`, `day_of_week`, `timestamp`,
`weather_join_hour`, `*_is_outlier` flags) were kept — not part of the
original raw schema, but useful inputs for feature engineering (M3).

The final table (176,701 rows, 33 columns) is saved to
`data/processed/flowcast_clean.parquet`. Parquet was chosen over CSV to
preserve exact dtypes (datetime, bool, float) and for faster reload in
later pipeline stages.

---

## M3 — Feature Engineering

Built per PRD Section 10.1's concept-to-application map. All lag and
rolling features are computed within each road segment in strict time
order (sorted by road_id + timestamp, grouped by road_id), with
rolling windows shifted before aggregation — this guarantees no
feature uses information from a future window relative to the
prediction time (verified by hand on real data at each step; see
commit history).

**Temporal:** hour/day_of_week cyclical (sin/cos) encodings, so models
treat time as circular rather than a flat scale. Plus `is_weekend` and
`is_rush_hour` (weekday 7-9am/5-7pm) flags.

**Lag features:** traffic_volume and avg_speed at t-1 (30min), t-2
(1h), t-48 (same window, previous day) — per road segment.

**Rolling statistics:** rolling mean/std of traffic_volume and
avg_speed over the previous 4 and 8 windows (2h/4h) — shifted to
exclude each row's own value from its own window.

**Capacity:** volume-to-capacity ratio (v_c_ratio) and
capacity_headroom (remaining capacity before saturation).

**Weather:** rain_flag, low_visibility_flag (<1000m, standard
meteorological fog threshold, confirmed against this dataset's actual
301-10,000m range), and temperature_band (Cold/Mild/Hot, based on this
dataset's actual 5.8-29.8°C range).

**Calendar interactions:** holiday_peak_interaction (public_holiday ×
is_rush_hour — captures that a holiday rush hour behaves differently
from a normal one) and days_to_event (distance in days to the nearest
event; 0 on the event day itself, verified against a real event date).

**Categorical encoding:** weather_condition_clean and temperature_band
one-hot encoded (cheap, no false ordering); road_id label-encoded
(single integer column, avoids 25 mostly-zero one-hot columns —
appropriate since M5 uses tree-based models that don't assume
numeric ordering between categories).

**Output:** 176,701 rows, 71 columns at first build (75 after the
post-hoc fix below), saved to `data/processed/flowcast_features.parquet`.

### Post-Hoc Fix: Weather Imputation Gap

During M4's formal validation step, it was discovered that temperature
(2,708 nulls) and visibility (1,806 nulls) had never been imputed — M2
originally only built imputation for traffic_volume/avg_speed/occupancy.
These gaps were small in the raw weather file (167/111 out of 10,872
rows) but multiplied across the merge (each weather reading maps to
multiple traffic rows). Fixed via time-based interpolation per weather
station (more appropriate than grouped-median, since weather varies
smoothly hour-to-hour rather than following traffic's strong
time-of-day pattern). Full pipeline re-run and re-verified: 0 nulls
remain in temperature/visibility, confirmed by validate_final_dataset().

### Post-Hoc Fix: congestion_level Not One-Hot Encoded

Discovered while defining M5's feature sets: congestion_level (current
window) had never been one-hot encoded in M3, despite weather_condition
and temperature_band both being handled. Fixed by adding
congestion_Free-flow/Heavy/Moderate/Severe to add_categorical_features().
This is NOT a leakage risk when used as a feature for target_congestion_next
(forecasting next window's congestion from the CURRENT window's congestion
is legitimate, unlike v_c_ratio/capacity_headroom, which are mathematically
derived from the current traffic_volume itself). Shape: 71 → 75 columns.

---

## M4 — EDA & Reporting

Exploratory analysis of the feature-engineered dataset, covering all 5
PRD-required mathematical concepts (descriptive statistics, spread,
correlation, covariance/multicollinearity, normality) — full analysis
in `notebooks/02_eda.ipynb`.

Key findings: identified target-leakage risks (`v_c_ratio`,
`capacity_headroom`, `vehicle_count` must be excluded when
`traffic_volume` is the regression target), severe multicollinearity
among lag/rolling features (relevant for linear models in M5),
confirmed class imbalance on both classification targets
(`congestion_level`, `accident_count`), and retroactively validated
M2's choice of grouped IQR over z-score for outlier detection (the
underlying data is not normally distributed).

EDA also surfaced and fixed a real gap: `temperature`/`visibility`
had never been imputed (see `reports/data_quality.md` Section 3) —
caught by M4's formal validation step, not earlier manual checks.

**Full report:** [`reports/data_quality.md`](reports/data_quality.md)
— defect log, resolution methods, EDA findings, validated guarantees,
and known limitations, consolidated across M1–M4.

---

## M5 — Classical ML Engine

The full results and selection write-up is in
[`reports/model_selection.md`](reports/model_selection.md); this section
records the method and the reasoning as the work progressed.

### Forecasting Target Construction
Per PRD 11.1, all 4 targets are FORWARD-LOOKING ("next window"), not
same-window estimations — this is genuine forecasting. Built via
shift(-1) grouped by road_id (mirroring M3's backward shift() for lag
features). accident_count was first binarized (accident_flag: 0 vs
1+, per M4's class-imbalance finding) before shifting.

Verified by hand: target_volume_next on row N exactly matches
traffic_volume on row N+1 for the same road; the last row of each
road's series correctly shows NaN (25 nulls per target = 1 per road,
expected — these rows are dropped before training).

### Time-Based Split
Per PRD 11.3, split chronologically (never randomly) to respect
temporal ordering and avoid leaking future information into training:
Train 70% (2025-01-01 to 2025-04-16, 123,691 rows), Validation 15%
(2025-04-16 to 2025-05-09, 26,483 rows), Test 15% (2025-05-09 to
2025-05-31, 26,502 rows). The 25 rows with no next-window target
(each road's final timestamp) were dropped before splitting. The first
1,200 training rows lack the 48-step lag and are dropped at modelling
time (122,491 rows used for fitting).

Leakage guards, applied throughout: chronological split; `shift(1)`
before every rolling statistic; scalers fit on training rows only;
hyperparameters tuned on validation only; test scored once per final
model; seed 42.

### Project Structure Note (M5)

To avoid re-running the full data pipeline on every model experiment,
M5 is split: `src/ml_models.py` holds shared functions (target
construction, time-based split, feature selection, scaling, metrics)
plus a __main__ block that does one-time data prep and saves the
train/val/test splits to `data/processed/model_data_volume.pkl`.
Per-model scripts (`src/train_decision_tree.py`,
`src/train_random_forest.py`, etc.) load this pickle rather than
reprocessing raw data each run. **Important:** rerun `ml_models.py`
first if anything upstream (M3 features, targets, split ratios)
changes, since the per-model scripts depend on the pickle being current.
`run_pipeline.py` runs the stages in the correct order.

### Linear Regression Baseline (target_volume_next)

sklearn LinearRegression: RMSE 77.85, MAE 55.59, MAPE 15.19%, R² 0.927
(PRD target: MAPE ≤12%, not met by this baseline).

Error analysis (see notebooks/03_model_diagnostics.ipynb) found MAPE
is concentrated in low-volume windows: 24.2% in the lowest quintile of
actual traffic_volume vs. 10.8% in the highest — consistent with M4's
finding that traffic_volume is right-skewed and non-normal. A
log-transformed target was tested (log1p(volume) as training target,
expm1 to de-transform predictions) but did not meaningfully improve
MAPE (14.48%) while degrading RMSE/R² (97.81 / 0.885) — indicating
the limitation is Linear Regression's model capacity (a single global
linear relationship can't capture both low-traffic and high-congestion
regimes well), not merely a scale/transform issue.

This is expected and consistent with the PRD's own framing of Linear
Regression as an "interpretable baseline," with tree-based models
(Decision Tree, Random Forest, XGBoost) expected to perform better on
this non-linear, non-normal data (per M4's normality findings).

### Linear Regression — From-Scratch NumPy (Build-it-once rule)

Implemented via batch gradient descent (MSE cost, analytic gradients),
no sklearn. First attempt (lr=0.01, 1000 iter) under-converged
(MAPE 16.69% vs sklearn's 15.19%) — cost was still visibly decreasing
at iteration 900, not yet at the optimum. A second attempt at lr=0.1
diverged entirely (cost grew to inf/NaN within ~500 iterations) — too
large a step size caused gradient descent to overshoot the cost
minimum and compound exponentially; this failure mode is now guarded
against (training stops early with a warning if cost becomes non-finite).

Final: lr=0.03, 3000 iterations — smooth, monotonic convergence to
RMSE 77.98, MAE 55.83, MAPE 15.35%, R² 0.9268 — within 0.2% of
sklearn's closed-form solution (RMSE 77.85, MAPE 15.19%, R² 0.9270)
on every metric, confirming the implementation correctly solves the
same optimization problem via a different method.

### Decision Tree

Unconstrained tree overfit severely (train RMSE 0.00/R² 1.0, test
RMSE 93.50/MAPE 14.82%) — perfectly memorized training data. Tuned
max_depth via validation set (grid: 3/5/8/10/15/None); max_depth=10
was optimal (val MAPE 11.22%), confirming the expected bias-variance
U-curve (too shallow underfits, too deep overfits).

**Final (test):** RMSE 71.87, MAE 48.09, **MAPE 11.50%** (PRD target
≤12%: **PASS** — first model to meet it), R² 0.9378.

**Feature importance investigation.** The tuned tree (max_depth=10)
showed traffic_volume at 90.4% feature importance — investigated
rather than accepted at face value. Retraining without traffic_volume
caused only a marginal MAPE increase (11.50% → 11.74%, R² 0.9378 →
0.9371), confirming this is REDUNDANCY, not fragility: the removed
signal is substitutable via other multicollinear features
(congestion_Free-flow 59.9% importance, occupancy 8.5%, road_capacity
9.0% — consistent with M4's VIF findings). The model is robust to
losing its top feature, not dependent on it.

### Random Forest

Grid search over n_estimators (50/100/200) × max_depth (10/15/None)
on validation. Best: n_estimators=200, max_depth=None (val MAPE
10.10%) — notably, unconstrained depth performed WELL here (unlike
the single Decision Tree), since averaging across 200 independently-
sampled trees cancels out individual-tree overfitting, which is the
core mechanism bagging is designed to exploit.

**Final (test):** RMSE 63.45, MAE 42.65, **MAPE 10.19%** (PRD target:
**PASS**), R² 0.9515 — best regression result so far, beating Decision
Tree and both Linear Regression variants on every metric.

### XGBoost

Hyperparameter search over max_depth (4/6/8) × learning_rate
(0.01/0.05/0.1), with early stopping (20 rounds patience) on the
validation set rather than a fixed boosting-round count — lets each
configuration find its own natural stopping point. A follow-up check
with a higher ceiling (3000 rounds) confirmed the lr=0.01 configs had
genuinely converged, not been artificially capped, validating the
original comparison.

Best: max_depth=8, learning_rate=0.1 (val MAPE 10.11%, converging in
just 114 rounds).

**Final (test):** RMSE 61.99, MAE 41.81, **MAPE 9.98%** (first model
under 10%), R² 0.9537 — best result on every metric, confirming the
PRD's prediction as the top classical performer.

Feature importance is notably more distributed than Decision
Tree/Random Forest: traffic_volume drops to 66.0% (vs. 86-90% for the
tree-based bagging models), with is_rush_hour (6.3%), hour_cos (4.7%),
and avg_speed_rolling_mean_4/8 (2.5%/2.3%) all contributing
meaningfully. This reflects boosting's core mechanism — each
successive tree targets the residual errors of previous trees, so
once early trees exhaust traffic_volume's explanatory power, later
trees are forced to extract signal from the engineered features
(rush-hour flags, rolling stats, calendar effects) — a concrete
demonstration that M3's feature engineering work pays off.

### Travel Time (target_travel_time_next)

Same four models and protocol as volume: hyperparameters selected on
the validation set, final evaluation once on the untouched test set.
Primary metric is RMSE (PRD 13.2); the PRD sets no numeric threshold
for this target, so no pass/fail is reported. Selection used
validation RMSE. The Random Forest and XGBoost depth grids were
widened for this target after the first run put each winner at the
lower edge of its grid; the winners did not move (depth 10 and depth
4), confirming they are interior optima rather than grid artifacts.

The linear baseline is weak here (R² 0.72 vs 0.93 for volume),
consistent with M4's finding that travel_time is the most non-normal
column (skew 3.65, kurtosis 20.5). The tree models improve on it,
though RMSE improves less than MAPE (Decision Tree: RMSE 1.38→1.28,
MAPE 17.1%→11.8%), which suggests the rare long trips that dominate
RMSE remain hard — an inference from the pattern, not tested.

### Scoreboards (regression, test set)

**Volume (`target_volume_next`)**

| Model | RMSE | MAE | MAPE | R² | PRD target (≤12%) |
|---|---|---|---|---|---|
| Persistence (next = current) | 107.40 | 73.38 | 16.73% | 0.8611 | FAIL |
| Linear Regression (sklearn) | 77.85 | 55.59 | 15.19% | 0.9270 | FAIL |
| Linear Regression (NumPy scratch) | 77.98 | 55.83 | 15.35% | 0.9268 | FAIL |
| Decision Tree (depth=10) | 71.87 | 48.09 | 11.50% | 0.9378 | PASS |
| Random Forest (200, None) | 63.45 | 42.65 | 10.19% | 0.9515 | PASS |
| XGBoost (depth=8, lr=0.1, 114 rounds) | 61.99 | 41.81 | **9.98%** | **0.9537** | PASS |

**Travel time (`target_travel_time_next`)** — no PRD threshold

| Model | RMSE | MAE | MAPE | R² |
|---|---|---|---|---|
| Persistence (next = current) | 1.70 | 0.68 | 14.11% | 0.5788 |
| Linear Regression (sklearn) | 1.38 | 0.65 | 17.12% | 0.7233 |
| Linear Regression (NumPy scratch) | 1.38 | 0.65 | 17.08% | 0.7233 |
| Decision Tree (depth=8) | 1.28 | 0.54 | 11.79% | 0.7611 |
| Random Forest (200, depth 10) | 1.13 | 0.48 | 10.32% | 0.8142 |
| XGBoost (depth=4, lr=0.05, 439 rounds) | **1.09** | **0.45** | **9.53%** | **0.8260** |

Caveats: one chronological split with a ~3-week test window
(2025-05-09 to 2025-05-31) and one random seed; no significance test
on the margins between XGBoost and Random Forest (about 2.3% on volume
RMSE, 3.5% on travel-time RMSE). Within the XGBoost volume grid, the
winning configuration led the runner-up configuration on validation
MAPE by 0.017 points. Across families, Random Forest and XGBoost were
tied on volume validation MAPE (10.096% vs 10.109%); the tie was broken
on CV stability and cost (see *Selection and stability* below).

### Persistence Baseline

To check that the models add value beyond the strongest naive forecast,
each target was also scored with "next window = current window" on the
same test rows (26,502) as the models (rows shown in the tables above).

All trained models beat persistence on volume on every metric; the best
(XGBoost) reduces RMSE by 42% (107.40 → 61.99). On travel time the tree
models beat it on every metric (XGBoost RMSE 1.70 → 1.09, -36%); Linear
Regression beats it on RMSE/MAE/R² but not MAPE (17.12% vs 14.11%),
consistent with MAPE penalising small-value errors on this heavy-tailed
target.

Note: because traffic is strongly autocorrelated, persistence alone
reaches R² 0.86 on volume, so R² overstates the models' added value;
RMSE relative to persistence is the more informative comparison.

### Classification Targets: Setup and Baselines

Congestion (4-class) and accident risk (binary, any incident in the
next window) use the same chronological split as the regression
targets. All four congestion classes appear in every split (test:
Free-flow 60.0%, Moderate 24.2%, Heavy 9.8%, Severe 6.0%). Accident
positives in the full split: 1,156 (0.93%) train, 236 (0.89%) val, 260
(0.98%) test. (The modelling scripts fit on the 122,491 training rows
that remain after the lag-NaN drop, which contain slightly fewer
positives; `reports/model_selection.md` quotes that count.)

Congestion baselines (test set, 26,502 windows):

| Baseline | Macro-F1 | Accuracy |
|---|---|---|
| Always predict Free-flow | 0.1876 | 0.6003 |
| Persistence (next = current) | 0.6111 | 0.7757 |

The majority-class baseline reaches 60% accuracy with 0.19 macro-F1,
which is why macro-F1 is the headline metric. Persistence errors are
almost entirely single-step (e.g. Heavy ↔ Moderate/Severe); its weakest
classes are Heavy (F1 0.40) and Severe (0.48). The PRD target is
macro-F1 ≥ 0.80.

### Congestion Classifiers (FR-08)

Same protocol as the regressors: class imbalance handled with class
weights (balanced) where validation showed a benefit, hyperparameters
chosen on validation macro-F1, test scored once.

| Model | Val macro-F1 | Test macro-F1 | Test accuracy |
|---|---|---|---|
| Always Free-flow | — | 0.1876 | 0.6003 |
| Persistence | — | 0.6111 | 0.7757 |
| Linear SVM (full train, C=10, balanced) | 0.7049 | 0.7210 | 0.8410 |
| RBF SVM (20,000-row train subsample, C=3) | 0.7197 | 0.7245 | 0.8461 |
| Decision Tree (depth 10) | 0.7290 | 0.7449 | 0.8568 |
| **Random Forest (100 trees, depth 15) — selected** | 0.7420 | **0.7520** | 0.8666 |
| XGBoost (depth 6, balanced, 423 trees) | 0.7459 | 0.7555 | 0.8607 |

The RBF SVM is trained on a stratified subsample because kernel SVM cost
grows roughly with the square of the training rows; the linear SVM uses
all rows. All models fall short of the PRD target (macro-F1 ≥ 0.80).

### Why Congestion Misses 0.80: Label Structure

The congestion label is a deterministic band of the volume-to-capacity
ratio:

`V/C = traffic_volume / (0.5 × road_capacity)`

with bands Free-flow < 0.5, Moderate < 0.8, Heavy < 1.0, Severe ≥ 1.0.
The 0.5 factor reflects 30-minute windows against an hourly capacity.
This reproduces the stored label for **99.56%** of rows (175,932 of
176,701). A first attempt at this check omitted the 0.5 factor and
returned a macro-F1 of 0.19, which was the signal that the window
length mattered.

Consequence: congestion classification is volume forecasting plus a
threshold. Banding the *true* next volume gives macro-F1 **0.9934**
(oracle), so the label is recoverable and the gap to 0.80 is
**forecast error**, not label noise.

`src/baseline_forecast_then_band.py` tests this directly (predict next
volume, divide by 0.5 × road capacity, apply the bands):

| Volume forecaster | Test macro-F1 | Test accuracy |
|---|---|---|
| Decision Tree (11.50% MAPE) | 0.7208 | 0.8454 |
| Random Forest (10.19% MAPE) | 0.7551 | 0.8669 |
| XGBoost (9.98% MAPE) | 0.7568 | 0.8687 |
| *Oracle (band the true next volume)* | *0.9934* | *0.9959* |

Forecast-then-band matches the direct classifiers, and errors
concentrate in the narrow Heavy band (V/C 0.8–1.0). Reaching 0.80
therefore needs a materially better volume forecast. M6 tested this: the GRU
forecast, banded the same way, scores macro-F1 0.7636 ± 0.0027 (see M6), a real
but small gain, so the target remains unmet.

### Accident Risk (FR-08)

Binary target (any accident in the next window), 0.94% positive. Primary
metric ROC-AUC (PRD target ≥ 0.75), with PR-AUC and recall at a
validation-chosen threshold reported alongside.

| Model | Val ROC-AUC | Test ROC-AUC | Test PR-AUC |
|---|---|---|---|
| Constant score | — | 0.5000 | — |
| Persistence (current accident) | — | 0.5009 | — |
| Logistic Regression (balanced, C=1) | 0.5781 | 0.6134 | 0.0201 |
| Decision Tree (depth 3) | 0.5719 | 0.6140 | 0.0171 |
| Random Forest (depth 8) | 0.5429 | 0.6122 | 0.0173 |
| **XGBoost (depth 3, 9 trees) — selected** | 0.5782 | **0.6288** | 0.0186 |

Not met (0.63 vs 0.75). Persistence scores 0.5009, so a current
accident says nothing about the next window; the strongest single
feature (inverted `avg_speed`) reaches about 0.60 AUC on its own, so
the models mostly learn "busier, slower roads have more accidents". Four
model families land within 0.02 of each other and early stopping halts
after 4–9 trees, the pattern of a weak signal. With 260 test positives,
a 95% interval on AUC is roughly ±0.04: the models cannot be separated
from each other, while the gap to 0.75 is far outside that. At the
validation-chosen threshold XGBoost catches 84 of 260 accidents with
3,202 false alarms (precision about 2.6%), so the output should be
presented as a low-confidence risk score, not an alert.

### Selection and Stability

Hyperparameters were tuned on a single chronological validation slice
(not a CV-based search, a simplification relative to PRD 11.3).
Stability of the selected configurations was then measured with
forward-chaining time-series CV on the training window (4 expanding
folds; validation and test slices untouched).

- **Volume and travel time:** XGBoost ranked first in all 4 folds (MAPE
  11.08 ± 1.00%, RMSE 1.118 ± 0.074) and is the cheapest to fit and score
  among the strong models; Random Forest was within 0.04 to 0.4 MAPE
  points in each volume fold but 32× slower to fit (1.9 s vs 60.8 s).
  The ordering of all model families was identical in every fold.
- **Congestion:** Random Forest and XGBoost were within noise of each
  other (CV macro-F1 0.7474 ± 0.011 vs 0.7439 ± 0.015; Random Forest
  ahead in 3 of 4 folds). Random Forest was chosen on the higher CV mean,
  lower fold variance and lower cost. XGBoost has the slightly higher
  validation and test score, so this is a documented tie-break, not a
  validation win. Random Forest and XGBoost both beat the Decision Tree
  and persistence in every fold.
- **Policy:** primary rule is the best validation metric, fixed per
  target; when the top scores are within noise, break ties on CV
  stability, then cost, then interpretability (PRD 11.4). This policy
  was written down after the validation, CV and test results had been
  seen, so it is not pre-registered.

Folds differ in training size and test period, so the spread reflects
both.

| Target | Selected | Basis |
|---|---|---|
| Volume | XGBoost | validation tie with Random Forest; won 4/4 CV folds; ~32× cheaper |
| Travel time | XGBoost | best on validation, test, and 4/4 CV folds |
| Congestion | Random Forest | within-noise tie with XGBoost; higher CV mean, lower variance, cheaper |
| Accident risk | XGBoost | best validation AUC (tie with Logistic Regression, 0.5782 vs 0.5781) |

### Model Export (FR-12)

`src/export_models.py` fits each selected model on the training window
only and saves a joblib bundle (model, scaler, feature list, target,
class labels, decision threshold, library versions) to
`models/<task>_model.joblib`, with a human-readable
`models/<task>_model_card.md`. Each model is then reloaded and checked to
reproduce its predictions exactly. Models are loaded, not retrained, at
inference time.

### Deviations and Limitations

- Tuning used one validation slice, not a cross-validated search (PRD
  11.3); CV measures the stability of the selected configurations only.
- The tie-break policy was formalised after results were seen (above).
- RBF SVM trained on a 20,000-row stratified subsample.
- One period (January–May 2025) and 25 road segments; other seasons or
  roads are untested.
- Accident-risk metrics rest on 260 test positives and are noisy.
- Congestion and accident-risk PRD targets are not met (analysed above).
- Time-grid gaps: 2.5% of half-hour windows are absent from the sensor log, so
  row-order lags, rolling features and next-window targets span longer than
  their names say around gaps (`lag_48` is exactly 24 h back for 27.6% of test
  rows; 682 test targets, 2.6%, are 60–90 min ahead). Measured, not corrected;
  details and numbers in the M6 section.
- FR-11 (confidence estimate, *Should*) is not yet implemented.

---

## M6 — Deep Learning (GRU volume forecaster)

Full write-up, with the search table and per-seed results:
[`reports/dl_benchmark.md`](reports/dl_benchmark.md). Model card:
`models/volume_gru_model_card.md`.

### Design
A GRU (hidden 64, one layer, dropout before the dense head) reads the previous
48 half-hour windows (24 h) of one road and predicts the next window's volume.
Road identity enters through an 8-dimensional embedding joined to the final
hidden state. Weights are randomly initialised and trained from scratch (no
pre-trained weights). The per-step features follow M5's rules for the volume
target (same exclusions) minus the lag and rolling columns, which the network
learns from the window. Scaling follows PRD section 10: min-max for bounded
columns, z-score for the rest, fitted on training rows only.

### Time-grid gaps (found while building the windows)
About 2.5% of half-hour windows (4,499 of 181,200) are absent from the sensor
log, so about 70% of 48-step windows contain one. M5's lag, rolling and
next-window features work on row order, so around a gap they span longer than
their names say: `lag_48` is exactly 24 h back for only 27.6% of test rows, and
682 test targets (2.6%) are 60–90 minutes ahead, where XGBoost's volume MAPE is
14.63% against 9.98% overall (about 0.12 points pessimistic overall). No leakage:
every affected feature still uses past rows only. This was measured
(`src/check_gap_impact.py`) and documented and M5 was not rerun. For M6 each road
is placed on the full 30-minute grid; a missing window is carried forward from the
last real reading and flagged by an `observed` input channel, so no samples are
dropped.

### Leakage guards and checks
`src/sequences.py` asserts, on the real data: the test samples are exactly M5's
26,502 rows; every window ends at its own timestamp and never looks ahead; each
window holds one road; observed steps equal the raw reading; each target is the
volume of the next recorded window; scaler statistics come only from training
rows. The check was shown to catch an injected one-step forward leak, and a
sample with a 60-minute-ahead target was verified by hand against the parquet.
A tiny-set overfit test (scaled MSE 0.61 → 0.0000) and the persistence baseline
(reproducing M5's RMSE 107.40, MAPE 16.73% on the windows) confirm the model
and pipeline before any tuning.

### Training and search
MSE loss, Adam, mini-batches, gradient clipping, learning-rate reduction on
plateau, early stopping on validation loss with best weights restored. 14
configurations were searched on validation only (sequence length, hidden size,
layers, dropout, learning rate, batch size, varied one at a time); the test
slice was not scored during the search. The optimum is flat: validation RMSE
spans 54.97–56.21, the top five lie within 0.35, and sequence length, depth and
width barely matter. The pre-declared rule (lowest validation RMSE) selected
dropout 0.1, a 0.12 margin over the default that is within seed noise.

### Result (volume, test set, same 26,502 rows as M5)

| Model | RMSE | MAE | MAPE | R² |
|---|---|---|---|---|
| Persistence | 107.40 | 73.38 | 16.73% | 0.8611 |
| XGBoost (best classical) | 61.99 | 41.81 | 9.98% | 0.9537 |
| **GRU, 5 seeds (mean ± std)** | **57.36 ± 0.86** | **38.83 ± 0.65** | **9.35 ± 0.24%** | **0.960 ± 0.001** |

All five seeds beat XGBoost on RMSE and MAPE; RMSE is 7.5% lower on average, so
the PRD's deep-vs-classical criterion is met. The deployed model is the seed
with the lowest validation RMSE (seed 42, test RMSE 56.70); the five-seed mean
is the fair estimate of expected error. Caveats: one three-week test window; the
GRU reads 48 raw steps while XGBoost reads engineered lag/rolling features, so
the comparison is not like for like; two of the seeds appear to stop early
(patience 6), which a longer patience might help (untested).

### Congestion from the GRU forecast
Banding the GRU's volume forecast with the same V/C rule as M5 gives congestion
macro-F1 **0.7636 ± 0.0027** (5 seeds) against 0.7568 for XGBoost's banded forecast
and 0.7520 for the selected Random Forest classifier; the oracle is 0.9934. A
7.5% RMSE improvement bought +0.007 macro-F1: Heavy and Severe (per-class F1
0.634 and 0.641 for one seed) sit in narrow V/C bands and hold the average down.
A rough extrapolation from three points suggests about half the current error
would be needed for 0.80 (an illustration, not a tested result). Target not met.

### Multi-task congestion head (PRD 12.1)
`src/dl_multitask.py` puts a second head on the same GRU trunk: a 4-class
congestion output trained with class-weighted cross-entropy (inverse training
frequency, fitted on train rows only) alongside the volume head. Loss =
MSE(volume) + λ · CE(congestion). Everything else (windows, split, scaling,
optimiser, test rows) is unchanged. Rules were fixed before any run: λ chosen on
validation only from {0.1, 0.3, 1.0}; a λ qualifies only if validation volume RMSE
stays within 1% of the single-task model's (54.97, limit 55.52); among
qualifying values the best validation macro-F1 wins; the test set is scored once
per final run. λ = 0.3 had the best head F1 but cost 1.8% of volume RMSE and was
excluded; **λ = 0.1** was selected (volume cost 0.4%).

| Test, 5 seeds (mean ± std) | Multi-task GRU, λ = 0.1 | Reference |
|---|---|---|
| Volume RMSE | 56.99 ± 0.18 | single-task GRU 57.35 (same seeds); XGBoost 61.99 |
| Congestion macro-F1, class head | **0.7560 ± 0.0025** | Random Forest 0.7520; PRD target 0.80 |
| Congestion macro-F1, banding the network's own volume | 0.7657 ± 0.0015 | single-task banded 0.7636 ± 0.0027 |

The head does not reach 0.80 (short by 0.044) and beats the Random Forest only
slightly (+0.004, about 1.5 seed standard deviations). Adding it did not hurt
volume. On every seed the class head scores below banding the same network's
volume output, a plausible sign that the label, being a deterministic V/C band
of next volume, is better reached by forecasting volume and thresholding it
(an untested explanation). The oracle that bands the true volume scores 0.9934,
so the shortfall is forecast error near the band boundaries, not label noise.
These stages are run by hand (`--stage sanity | search | select | seeds |
summary`, about 3 hours in total) and are not yet part of `run_pipeline.py`.

### Not done
Bidirectional LSTM and TCN comparisons, an LSTM run (supported by
`--cell lstm`), travel-time and accident sequence models, multi-task variants
beyond one head at three loss weights, and an uncertainty estimate (FR-11).

---

## Roadmap

- **M6 (housekeeping):** add the multi-task stages to `run_pipeline.py`.
- **M7 — Dashboard:** Streamlit app reading precomputed tables from one build
  script (predictions, metrics, importances, analytics aggregates), with
  split-conformal intervals plus class probabilities as the FR-11 confidence
  estimate, then the upload/predict module (which needs an inference helper that
  runs the M3 feature step and the window builder on new data).
- **Open:** FR-11 confidence estimate (planned inside M7, as above).