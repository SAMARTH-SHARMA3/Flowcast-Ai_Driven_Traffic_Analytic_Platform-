# FlowCast — Classical ML: results and model selection (M5)

This report records what was trained, how models were evaluated and selected, the results for each prediction target, and where the PRD targets were and were not met. All figures are on the held-out **test** slice unless stated otherwise; the test slice was scored once per final model and never used for selection.

## 1. Summary and PRD status

| PRD item | Target | Result | Status |
|---|---|---|---|
| Volume forecast accuracy (FR-07) | MAPE ≤ 12% | **9.98%** (XGBoost, test) | **Met** |
| Travel-time forecast (FR-07) | no numeric target | RMSE 1.09, R² 0.826 (XGBoost) | n/a |
| Congestion classification (FR-08) | macro-F1 ≥ 0.80 | **0.7520** (Random Forest, selected); best observed 0.7555 | **Not met** |
| Accident-risk classification (FR-08) | ROC-AUC ≥ 0.75 | **0.6288** (XGBoost) | **Not met** |
| SVM baseline (FR-08) | included | Linear 0.7210, RBF 0.7245 (congestion macro-F1) | Done |
| Persist and reload models (FR-12) | no retraining at inference | Verified: identical predictions after reload | **Met** |
| Confidence / uncertainty estimate (FR-11, Should) | — | not implemented | Open |

Winners: **volume — XGBoost; travel time — XGBoost; congestion — Random Forest; accident risk — XGBoost.** Section 6 gives the reasons. The two classification targets miss the PRD thresholds; Section 8 explains why, with evidence.

## 2. Evaluation protocol

- **Data:** 176,701 rows (25 road segments, 30-minute windows, 2025-01-01 to 2025-05-31). Each target is the *next* window's value, so the 25 final rows (one per road) with no next window are dropped (176,676 remain).
- **Chronological split, no shuffling:** train 123,691 rows (2025-01-01 to 2025-04-16), validation 26,483 rows (2025-04-16 to 2025-05-09), test 26,502 rows (2025-05-09 to 2025-05-31). Lag and rolling features are computed per road from past rows only; the first 1,200 training rows lack the 48-step lag and are dropped for modelling.
- **Leakage guards:** features sorted by road and time; rolling features use `shift(1)` first; scalers are fit on training rows only; hyperparameters are chosen on the validation slice only; test is scored once per final model.
- **Targets and primary metrics:** volume (MAPE, plus RMSE/MAE/R²), travel time (RMSE, plus MAE/MAPE/R²), congestion 4-class (macro-F1), accident risk binary (ROC-AUC; PR-AUC and recall at a validation-chosen threshold reported alongside).
- **Seeds:** all randomness uses seed 42.
- **Baselines:** persistence (next = current) for every target, and majority-class for classification.

## 3. Results by target

### 3.1 Volume (`target_volume_next`) — lower is better

| Model | Val MAPE | Test RMSE | Test MAE | Test MAPE | Test R² |
|---|---|---|---|---|---|
| Persistence | — | 107.40 | 73.38 | 16.73% | 0.8611 |
| Linear Regression (sklearn) | — | 77.85 | 55.59 | 15.19% | 0.9270 |
| Linear Regression (NumPy, from scratch) | — | 77.98 | 55.83 | 15.35% | 0.9268 |
| Decision Tree (depth 10) | 11.22% | 71.87 | 48.09 | 11.50% | 0.9378 |
| Random Forest (200 trees, depth None) | 10.10% | 63.45 | 42.65 | 10.19% | 0.9515 |
| **XGBoost (depth 8, lr 0.1, 114 rounds)** | 10.11% | **61.99** | **41.81** | **9.98%** | **0.9537** |

The from-scratch gradient-descent Linear Regression matches the sklearn version to within 0.2 percentage points, which verifies the implementation.

### 3.2 Travel time (`target_travel_time_next`) — lower RMSE is better

| Model | Val RMSE | Test RMSE | Test MAE | Test MAPE | Test R² |
|---|---|---|---|---|---|
| Persistence | — | 1.70 | 0.68 | 14.11% | 0.5788 |
| Linear Regression (sklearn) | — | 1.38 | 0.65 | 17.12% | 0.7233 |
| Linear Regression (NumPy, from scratch) | — | 1.38 | 0.65 | 17.08% | 0.7233 |
| Decision Tree (depth 8) | 1.17 | 1.28 | 0.54 | 11.79% | 0.7611 |
| Random Forest (200 trees, depth 10) | 1.097 | 1.13 | 0.48 | 10.32% | 0.8142 |
| **XGBoost (depth 4, lr 0.05, 439 rounds)** | **1.068** | **1.09** | **0.45** | **9.53%** | **0.8260** |

Persistence has a lower MAPE than Linear Regression (14.11% vs 17.12%) while Linear Regression has the lower RMSE. Selection uses RMSE, the PRD's primary regression metric.

### 3.3 Congestion (`target_congestion_next`, 4 classes) — higher macro-F1 is better

Test class mix: Free-flow 60.03%, Moderate 24.16%, Heavy 9.84%, Severe 5.97%.

| Model | Val macro-F1 | Test macro-F1 | Test accuracy |
|---|---|---|---|
| Majority class (always Free-flow) | — | 0.1876 | 0.6003 |
| Persistence (next = current band) | — | 0.6111 | 0.7757 |
| Linear SVM (full train, C=10, balanced) | 0.7049 | 0.7210 | 0.8410 |
| RBF SVM (20,000-row subsample, C=3) | 0.7197 | 0.7245 | 0.8461 |
| Decision Tree (depth 10) | 0.7290 | 0.7449 | 0.8568 |
| **Random Forest (100 trees, depth 15)** | 0.7420 | **0.7520** | 0.8666 |
| XGBoost (depth 6, balanced, 423 trees) | 0.7459 | 0.7555 | 0.8607 |

"Forecast volume, then band" reference (predict next volume, divide by 0.5 × road capacity, apply the V/C bands):

| Volume forecaster | Test macro-F1 | Test accuracy |
|---|---|---|
| Decision Tree (11.50% MAPE) | 0.7208 | 0.8454 |
| Random Forest (10.19% MAPE) | 0.7551 | 0.8669 |
| XGBoost (9.98% MAPE) | 0.7568 | 0.8687 |
| *Oracle: band the true next volume* | *0.9934* | *0.9959* |

### 3.4 Accident risk (`target_accident_next`, binary, 0.94% positive)

Positives: train 1,151, validation 236, test 260.

| Model | Val ROC-AUC | Test ROC-AUC | Test PR-AUC |
|---|---|---|---|
| Constant score | — | 0.5000 | — |
| Persistence (current accident) | — | 0.5009 | — |
| Logistic Regression (balanced, C=1) | 0.5781 | 0.6134 | 0.0201 |
| Decision Tree (depth 3) | 0.5719 | 0.6140 | 0.0171 |
| Random Forest (depth 8) | 0.5429 | 0.6122 | 0.0173 |
| **XGBoost (depth 3, 9 trees)** | 0.5782 | **0.6288** | 0.0186 |

At the validation-chosen threshold (maximising F1), XGBoost catches 84 of 260 accidents (recall 0.32) with 3,202 false alarms (precision about 2.6%; base rate 0.98%).

## 4. Time-series cross-validation stability (PRD 11.3 / 11.4)

Forward-chaining CV on the **training window only**: 5 contiguous time blocks, 4 expanding folds (training rows 24,748 / 49,496 / 74,230 / 98,976; test blocks 2025-01-22→02-12, 02-12→03-05, 03-05→03-26, 03-26→04-16). Each model is run at the configuration already selected on the validation slice; no re-tuning.

**Volume (MAPE %, lower is better)**

| Model | Mean ± std | Best fold | Worst fold | Folds won | Fit (s) | Predict (ms / 1k rows) |
|---|---|---|---|---|---|---|
| XGBoost | **11.08 ± 1.00** | 10.16 | 12.06 | 4 of 4 | 1.9 | 0.83 |
| Random Forest | 11.29 ± 0.89 | 10.43 | 12.23 | 0 | 60.8 | 16.0 |
| Decision Tree | 12.82 ± 0.93 | 11.93 | 13.64 | 0 | 0.8 | 0.20 |
| Linear Regression | 16.14 ± 0.68 | 15.29 | 16.89 | 0 | 0.2 | 0.13 |
| Persistence | 16.89 ± 0.16 | 16.76 | 17.11 | — | — | — |

**Travel time (RMSE, lower is better)**

| Model | Mean ± std | Best fold | Worst fold | Folds won | Fit (s) | Predict (ms / 1k rows) |
|---|---|---|---|---|---|---|
| XGBoost | **1.118 ± 0.074** | 1.047 | 1.182 | 4 of 4 | 2.5 | 1.72 |
| Random Forest | 1.161 ± 0.069 | 1.077 | 1.220 | 0 | 37.3 | 4.02 |
| Decision Tree | 1.327 ± 0.111 | 1.208 | 1.433 | 0 | 0.8 | 0.20 |
| Linear Regression | 1.391 ± 0.054 | 1.324 | 1.439 | 0 | 0.2 | 0.13 |
| Persistence | 1.682 ± 0.077 | 1.623 | 1.790 | — | — | — |

**Congestion (macro-F1, higher is better)**

| Model | Mean ± std | Best fold | Worst fold | Folds won | Fit (s) | Predict (ms / 1k rows) |
|---|---|---|---|---|---|---|
| Random Forest | **0.7474 ± 0.011** | 0.7558 | 0.7316 | 3 of 4 | 3.0 | 2.64 |
| XGBoost | 0.7439 ± 0.015 | 0.7559 | 0.7223 | 1 of 4 | 11.2 | 8.22 |
| Decision Tree | 0.7214 ± 0.015 | 0.7365 | 0.7042 | 0 | 1.0 | 0.20 |
| Persistence | 0.6144 ± 0.010 | 0.6221 | 0.6013 | — | — | — |

Findings:
- **Ranking is stable.** For volume and travel time the order XGBoost > Random Forest > Decision Tree > Linear Regression > Persistence held in every fold. For congestion, Random Forest and XGBoost were ahead of the Decision Tree, and all were ahead of persistence, in every fold.
- **Spread is modest** (std about 6–9% of the mean for regression, 1.4–2% for congestion). Folds differ in both training size and test period, so the spread reflects data volume and drift together.
- **Fold 2 (12 Feb – 5 Mar) is the hardest** for the ensembles on volume and congestion. In that fold and fold 1 the volume ensembles sit slightly above the PRD's 12% (XGBoost 12.06%, Random Forest 12.23% in fold 2), when trained on only about 6 weeks of data; the 12% target is met on validation, test and the CV average.
- **Cost:** XGBoost fits about 32× faster than the Random Forest on volume (1.9 s vs 60.8 s) and predicts about 19× faster. All models are fast enough for a dashboard at inference time (under 20 ms per 1,000 rows).

## 5. Selection policy

1. **Primary rule, fixed per target in advance:** the best validation score — MAPE for volume, RMSE for travel time, macro-F1 for congestion, ROC-AUC for accident risk. Test is never used to choose.
2. **Tie-break (PRD 11.4):** when the top validation scores differ by less than noise, choose by stability across CV folds (mean and folds won), then by fit/predict cost, then by interpretability.

## 6. Selected models and reasons

| Target | Selected | Reason |
|---|---|---|
| Volume | **XGBoost** (depth 8, lr 0.1, 114 rounds) | Validation MAPE was a tie (Random Forest 10.096%, XGBoost 10.109%; a 0.013-point gap). Tie broken on CV: XGBoost won 4 of 4 folds (11.08 ± 1.00%) and is about 32× cheaper to fit. It also has the best test MAPE (9.98%). |
| Travel time | **XGBoost** (depth 4, lr 0.05, 439 rounds) | Best on validation RMSE (1.068), on test (1.09), and in 4 of 4 folds. No tie-break needed. |
| Congestion | **Random Forest** (100 trees, depth 15) | A statistical tie with XGBoost (validation 0.7420 vs 0.7459; CV mean 0.7474 vs 0.7439; test 0.7520 vs 0.7555 — each gap is within noise). Tie broken on higher CV mean, lower fold variance (0.011 vs 0.015) and lower cost. Note that XGBoost has the better validation and test scores; the choice is a documented tie-break. |
| Accident risk | **XGBoost** (depth 3, 9 trees, `scale_pos_weight` = neg/pos) | Validation AUC was a tie with Logistic Regression (0.5782 vs 0.5781); chosen by the validation rule. Logistic Regression is an equally defensible, simpler alternative. |

**Interpretability.** Tree ensembles expose feature importances; the Decision Tree and Linear Regression are the most transparent. Importances for correlated features (volume, vehicle count, rolling means, V/C) are spread across them, so they should not be read feature-by-feature. Main patterns: volume is dominated by the current `traffic_volume` (importance 0.90 Decision Tree, 0.86 Random Forest, 0.66 XGBoost; a Decision Tree without it loses only 0.24 MAPE points, 11.50% → 11.74%, because lag and rolling features substitute); travel time is dominated by the current `travel_time`; congestion by the current band and V/C; accident risk by traffic-load measures.

## 7. Why the congestion and accident targets were missed

**Congestion (macro-F1 0.75 vs 0.80).**
- The label is the volume-to-capacity band: it equals `V/C = traffic_volume / (0.5 × road_capacity)` bucketed at 0.5 / 0.8 / 1.0 for **99.56%** of rows (175,932 of 176,701); the 0.5 reflects 30-minute windows against an hourly capacity.
- Banding the *true* next volume scores macro-F1 **0.9934**, so the label is recoverable and not noisy. The shortfall is **forecast error**: a volume MAPE of about 10% moves windows across band boundaries.
- Evidence: forecast-then-band with an ordinary regressor (0.7551–0.7568) matches the direct classifiers (0.7520–0.7555), and every model makes the same errors — Severe called Heavy, Heavy called Severe or Moderate — concentrated in the narrow Heavy band (V/C 0.8–1.0).
- Implication: reaching 0.80 needs a materially better volume forecast, which is the aim of the deep-learning stage (M6).

**Accident risk (ROC-AUC 0.63 vs 0.75).**
- Persistence scores 0.5009: a current accident says nothing about the next window.
- The strongest single feature, `avg_speed` (inverted), reaches about 0.60 AUC on its own; the models (0.61–0.63) add little beyond "busier, slower roads have more accidents". Accident rate is 1.79% in the top volume decile against 0.94% overall.
- Four model families land at the same score, deeper trees do worse on validation, and XGBoost's early stopping halted after 4–9 trees — the pattern of a weak signal.
- With 260 test positives a 95% interval on AUC is roughly ±0.04, so the models cannot be separated from each other, while the gap to 0.75 is far outside that.
- At the chosen threshold precision is about 2.6%, so the output should be presented as a low-confidence risk score and not an alert.

## 8. Deviations from the PRD and limitations

- **Tuning used a single chronological validation slice, not a cross-validated search** (PRD 11.3). Stability of the selected configurations was then measured with time-series CV on the training window; this evidence does not replace a CV-based hyperparameter search.
- **The tie-break policy was written down after the validation, CV and test results had been seen.** It follows the wording of PRD 11.4, and it does not always agree with test (for congestion it favours the model with the slightly lower test score), but it was not pre-registered.
- **RBF SVM trains on a stratified 20,000-row subsample** of the training set (kernel cost grows roughly with the square of the rows); the linear SVM uses all rows.
- **Single period, 25 segments.** Data covers January–May 2025; performance on other seasons or roads is untested.
- **XGBoost volume grid edges.** The selected depth (8) and learning rate (0.1) sit at the edge of the searched grid; validation MAPE was flat across all configurations (10.11%–10.41%), so widening was not pursued.
- **Small positive count for accident risk** (260 in test) makes its metrics noisy.
- **Confidence estimates (FR-11, Should)** are not implemented.

## 9. Reproducing the results

```
python src/ml_models.py                       # splits, baselines, linear regression
python src/ml_models.py --target travel_time
python src/train_decision_tree.py [--target travel_time]
python src/train_random_forest.py [--target travel_time]
python src/train_xgboost.py [--target travel_time]
python src/train_decision_tree_clf.py         # congestion classifiers
python src/train_random_forest_clf.py
python src/train_xgboost_clf.py
python src/train_svm_clf.py
python src/baseline_forecast_then_band.py
python src/train_accident_clf.py
python src/cv_stability.py --task volume      # also travel_time, congestion
python src/export_models.py                   # models/ + model cards
```

Exported artefacts: `models/<task>_model.joblib` (model + scaler + feature list) and `models/<task>_model_card.md` for volume, travel time, congestion and accident risk. Reloaded models reproduce their test predictions exactly.