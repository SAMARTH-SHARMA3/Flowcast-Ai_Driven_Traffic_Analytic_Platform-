# FlowCast — Deep learning (M6): GRU volume forecaster and classical-vs-deep benchmark

This report records how the sequence model was built and evaluated, the hyperparameter search,
the multi-seed result, the head-to-head comparison with the M5 classical models, and what the
better forecast does for congestion. All test figures are on the same 26,502 test rows as M5.

## 1. Summary

| PRD item | Target | Result | Status |
|---|---|---|---|
| Sequence model beats best classical model on volume RMSE (§3.3) | RMSE < 61.99 (XGBoost) | **57.36 ± 0.86** over 5 seeds (all 5 below 61.99) | **Met** |
| Volume MAPE (§3.3) | ≤ 12% | **9.35 ± 0.24%** (XGBoost 9.98%) | Met |
| Congestion macro-F1 (§3.3) | ≥ 0.80 | **0.7636 ± 0.0027** (GRU forecast banded to V/C classes) | **Not met** |
| Second head for congestion class (§12.1) | macro-F1 ≥ 0.80 | **0.7560 ± 0.0025** (multi-task GRU head, λ = 0.1, 5 seeds); volume unharmed (RMSE 56.99) | **Not met** (Section 7) |
| FR-09 LSTM/GRU from scratch | no pre-trained weights | GRU, random initialisation | Done |
| FR-12 persist and reload | identical predictions | verified | Met |
| FR-11 confidence estimate (Should) | — | not implemented | Open |

Deployed model: `models/volume_gru_model.pt` (GRU, hidden 64, 1 layer, dropout 0.1, N = 48; seed 42, chosen
on validation), with a model card. Headline figures below are five-seed means.

## 2. Model and training protocol

- **Input.** The previous N = 48 half-hour windows (24 h) of one road. Each step carries the same
  per-step features as the M5 volume models (the same exclusions: `v_c_ratio`, `capacity_headroom`,
  `vehicle_count`), minus the lag and rolling columns, which a recurrent network learns from the
  window. Road identity enters through an 8-dimensional embedding joined to the last hidden state.
- **Output.** Next-window volume (z-scored; un-scaled before every metric).
- **Gaps.** About 2.5% of half-hour windows are missing from the sensor log, so about 70% of 48-step
  windows contain one. Each road is placed on the full 30-minute grid; a missing window is carried
  forward from the last real reading and flagged by an `observed` channel. No samples were discarded.
- **Samples and split.** Identical to M5: a row belongs to train, validation or test by its own
  timestamp (M5's cutoffs), the target is M5's `target_volume_next`, and the test rows are exactly M5's
  26,502. Validation and test windows may reach back into earlier splits (past inputs, not leakage).
- **Scaling.** Fit on training rows only: min-max for bounded columns (occupancy, visibility, pct_*),
  z-score for other continuous columns, binary and sin/cos columns unscaled; target z-scored.
- **Training.** MSE, Adam, mini-batches, gradient clipping 1.0, learning-rate reduction on plateau
  (×0.5, patience 2), dropout before the dense head, early stopping on validation loss with best
  weights restored (patience 6), seed fixed.
- **Checks before any tuning.** `src/sequences.py` asserts: test samples equal M5's test rows; each window
  ends at its sample timestamp and never looks ahead; each window holds one road; observed steps equal
  the raw reading; the target equals the next recorded window's volume; scaler statistics come from
  training rows only. The failure mode was injected on purpose in testing and the check caught it. A
  hand-check of a sample whose target is 60 minutes ahead matched the raw parquet. The model also
  overfits a 512-sample set to near-zero loss (scaled MSE 0.61 → 0.0000), and the persistence baseline
  recomputed on the windows reproduces M5 exactly (RMSE 107.40, MAPE 16.73%).

## 3. Hyperparameter search (validation only)

14 configurations were scored, one stage at a time, each stage varying settings around the best
validation RMSE so far. The test slice was not scored during the search (`--no-test`). The default
configuration's test score had been seen once before the search; it was not used to choose anything.

| Configuration | Best epoch | Val RMSE | Val MAPE |
|---|---|---|---|
| dropout 0.1 | 39 | **54.97** | 9.10% |
| default (N 48, hidden 64, 1 layer, dropout 0.2, lr 1e-3, batch 256) | 29 | 55.09 | 9.10% |
| N 24 | 27 | 55.21 | 9.11% |
| batch 128 | 20 | 55.25 | 9.13% |
| N 96 | 30 | 55.26 | 9.16% |
| lr 3e-4 | 22 | 55.27 | 9.24% |
| batch 512 | 18 | 55.32 | 9.19% |
| N 12 | 24 | 55.41 | 9.12% |
| hidden 128 | 17 | 55.44 | 9.07% |
| lr 3e-3 | 33 | 55.47 | 9.14% |
| dropout 0.3 | 29 | 55.72 | 9.36% |
| hidden 128, 2 layers | 13 | 55.75 | 9.14% |
| hidden 64, 2 layers | 17 | 55.78 | 9.57% |
| hidden 32 | 12 | 56.21 | 9.56% |

Findings: the optimum is flat. The whole search spans 54.97 to 56.21 and the top five lie within 0.35 RMSE,
which is smaller than the seed-to-seed spread (Section 4). Sequence length barely matters (N 12 is within
0.3 RMSE of N 96 and trains about four times faster), and larger or deeper networks did not help, so the
model is not capacity-limited. The selection rule, fixed in advance, was the lowest validation RMSE, which
picked dropout 0.1; the 0.12 RMSE margin over the default is not distinguishable from noise. Parameters
varied one at a time, so interactions between settings were not searched.

## 4. Five-seed result (selected configuration)

Seeds 42–46, budget up to 60 epochs (the search runs were capped at 40, and the winning run reached the
cap), test slice scored once per run.

| Seed | Best epoch | Val RMSE | Test RMSE | Test MAE | Test MAPE | Test R² |
|---|---|---|---|---|---|---|
| 42 | 39 | 54.97 | 56.70 | 38.35 | 9.23% | 0.9613 |
| 43 | 7 | 55.87 | 58.21 | 39.37 | 9.46% | 0.9592 |
| 44 | 24 | 55.61 | 56.67 | 38.37 | 9.20% | 0.9613 |
| 45 | 17 | 55.17 | 56.82 | 38.38 | 9.13% | 0.9611 |
| 46 | 5 | 56.78 | 58.38 | 39.69 | 9.72% | 0.9589 |
| **Mean ± std** | | 55.68 ± 0.71 | **57.36 ± 0.86** | 38.83 ± 0.65 | **9.35 ± 0.24%** | 0.960 ± 0.001 |

The run is deterministic for a fixed seed (the default run reproduced exactly on a second execution).
Seed 42 had the lowest validation RMSE of the five and is the deployed model; it is also the luckiest on
validation (54.97 against a mean of 55.68), so the search's top result overstates validation accuracy and
the five-seed mean is the fair estimate. The two weakest seeds, 43 and 46, are the two that stopped earliest (epochs 13 and 11), while seed 42 kept
improving until it stopped at epoch 45. Early stopping with patience 6 can therefore end a run before the
learning rate has decayed far enough, and a longer patience might narrow the spread. With five seeds this is
a hypothesis; it was not tested. (Best epochs are the epochs whose weights were restored; the first search
logs and the seed-46 run label a slightly later epoch with an equal validation loss, which is a reporting
artefact fixed in the code and does not change any predictions.)

## 5. Head-to-head with the classical models (volume, test set)

| Model | RMSE | MAE | MAPE | R² |
|---|---|---|---|---|
| Persistence (next = current) | 107.40 | 73.38 | 16.73% | 0.8611 |
| Linear Regression | 77.85 | 55.59 | 15.19% | 0.9270 |
| Decision Tree | 71.87 | 48.09 | 11.50% | 0.9378 |
| Random Forest | 63.45 | 42.65 | 10.19% | 0.9515 |
| XGBoost (best classical) | 61.99 | 41.81 | 9.98% | 0.9537 |
| **GRU, 5 seeds (mean ± std)** | **57.36 ± 0.86** | **38.83 ± 0.65** | **9.35 ± 0.24%** | **0.960 ± 0.001** |

The GRU lowers RMSE by 7.5% relative to XGBoost (61.99 → 57.36). Every seed beats XGBoost on both RMSE and
MAPE; the mean gap is about five seed standard deviations. On the 25,820 test rows whose target is exactly
30 minutes ahead, the GRU's RMSE is 56.27 ± 0.94.

Caveats: one chronological test window of about three weeks; the comparison is not like for like, since the
GRU reads 48 raw steps plus gap flags while XGBoost reads engineered lag and rolling features; XGBoost is a
single fit and was tuned on a smaller grid. The PRD frames the benchmark this way, and the report should
say so.

## 6. Congestion from the GRU forecast

The M5 analysis showed that the congestion label is the volume-to-capacity ratio banded
(V/C = volume ÷ (0.5 × road capacity); <0.5 Free-flow, <0.8 Moderate, <1.0 Heavy, else Severe; 99.56%
agreement) and that banding the true next volume scores macro-F1 0.9934. The GRU's volume forecast was
banded the same way and scored against the true next-window congestion class:

| Congestion method (test, 26,502 rows) | Macro-F1 |
|---|---|
| Random Forest classifier (M5 selected) | 0.7520 |
| XGBoost volume forecast, banded (M5) | 0.7568 |
| **GRU volume forecast, banded, 5 seeds** | **0.7636 ± 0.0027** |
| Oracle (true volume, banded) | 0.9934 |
| PRD target | 0.80 |

A better forecast does raise congestion macro-F1, but weakly: volume RMSE fell 7.5% while macro-F1 rose
0.007 over XGBoost's banded forecast and 0.012 over the selected Random Forest. Per-class F1 for the
first seed is Free-flow 0.962, Moderate 0.829, Heavy 0.634, Severe 0.641. The Heavy band is only 0.2 in
V/C wide, so forecast errors of a few dozen vehicles flip windows between neighbouring classes, which holds
the macro-average down. A rough straight-line extrapolation through three points (RMSE 63.5 → 0.755,
62.0 → 0.757, 57.4 → 0.764) suggests an RMSE near 30 would be needed for 0.80, about half the current error;
with diminishing returns the real requirement is likely larger. This is an illustration from three points,
not a tested result. The target is **not met**. A five-seed average forecast scored 0.7664 and is reported
as exploratory only.

## 7. Multi-task congestion head (PRD §12.1)

**Design.** One shared GRU trunk (the validation-selected configuration, unchanged) feeds two heads: the
volume head (MSE on z-scored volume, as before) and a congestion head (4 logits, class-weighted
cross-entropy on `target_congestion_next`). Loss = MSE + λ · CE. Class weights are inverse training
frequency, n / (4 · count): Free-flow 0.406, Moderate 1.052, Heavy 2.751, Severe 4.532 (fit on train rows
only). Windows, split, scaling, optimiser and the 26,502 test rows are identical to the single-task model.
Early stopping monitors the validation value of the combined weighted loss. Code: `src/dl_multitask.py`.

**Rules fixed before any run.** λ is chosen on validation only, from {0.1, 0.3, 1.0}, at seed 42. A λ
qualifies only if its validation volume RMSE is within 1% of the single-task GRU's for the same seed
(54.967, limit 55.517). Among qualifying values the highest validation macro-F1 wins; if none qualified
the experiment would be reported as negative and no seeds run. The test set is not scored during the
search. The 1% tolerance and the grid were my choices and were not tuned afterwards.

| λ | Best epoch | Val RMSE | RMSE ratio | Val macro-F1 (head) | Val macro-F1 (own volume, banded) | Qualifies |
|---|---|---|---|---|---|---|
| **0.1** | 33 | 55.185 | 1.004 | 0.7519 | 0.7508 | **yes (selected)** |
| 0.3 | 13 | 55.958 | 1.018 | 0.7547 | 0.7546 | no |
| 1.0 | 15 | 56.296 | 1.024 | 0.7439 | 0.7568 | no |

λ = 0.3 had the best head macro-F1 but cost 1.8% of volume RMSE, so the rule excluded it. The gap between
λ = 0.1 and 0.3 (0.003) is about the seed-to-seed spread, so the choice among qualifying values is close
to arbitrary; the rule was applied as written.

**Five-seed test result** (seeds 42–46, test scored once per seed; seed 42 reuses the validation-only
search checkpoint, which is the same deterministic run):

| Test (26,502 rows) | Multi-task GRU, λ = 0.1 | Reference |
|---|---|---|
| Volume RMSE | 56.99 ± 0.18 | single-task GRU 57.35 (same seeds); XGBoost 61.99 |
| Volume MAPE | 9.28 ± 0.07% | single-task GRU 9.35%; XGBoost 9.98% |
| **Congestion macro-F1, class head** | **0.7560 ± 0.0025** | M5 Random Forest 0.7520; PRD target 0.80 |
| Congestion macro-F1, 30-min-horizon rows only (class head) | 0.7589 ± 0.0025 | |
| Congestion accuracy (class head) | 0.855 – 0.861 | |
| Congestion macro-F1, banding the same network's volume output | 0.7657 ± 0.0015 | single-task banded 0.7636 ± 0.0027 |

**Reading.**
- The target is **not met**: the head is 0.044 short of 0.80.
- The head beats the M5 Random Forest by 0.004 (about 1.5 seed standard deviations), a small gain, and is
  0.0008 below the XGBoost-banded forecast (0.7568 in M5), i.e. level with it.
- Adding the head did not hurt volume: RMSE 56.99 against 57.35 for the single-task model on the same
  seeds, inside the single-task spread (±0.86). The 1% guard held.
- On every seed the class head scores below banding the same network's volume output (gap 0.009 to 0.011).
  A plausible reason is that the label is a deterministic V/C band of next volume, so forecasting volume
  and thresholding it is a cleaner route than learning the band boundaries as a separate classification;
  this explanation was not tested.
- The banded figure (0.7657) is 0.002 above the single-task banded figure (0.7636), within about one
  standard deviation; it is not claimed as an improvement. λ was chosen to protect volume accuracy, not to
  maximise it.
- Conclusion: no model built here reaches 0.80. The oracle that bands the true next volume scores 0.9934,
  so the shortfall comes from forecast error near the band boundaries, not from label noise.

## 8. Limitations and what was not done

- A single three-week test window (May 2025) and 25 segments; other seasons and roads are untested.
- Hyperparameters were searched one at a time (14 configurations), not jointly.
- Early stopping with patience 6 appears to stop some seeds early (Section 4); a longer patience was not tested.
- Gap steps carry features forward; the sin/cos time encodings at those steps are stale by 30–60 minutes.
  About 2.6% of targets are 60–90 minutes ahead (the same as in M5) and score a higher error.
- The multi-task head was tried at one seed per λ for selection (3 values), then five seeds; other loss
  weightings, per-class thresholds and larger trunks were not tried.
- Not done: a Bidirectional LSTM variant, a Temporal Convolutional Network (optional in the PRD), an LSTM run (the code
  supports `--cell lstm`; the GRU was chosen), travel-time and accident sequence models, and an
  uncertainty estimate (FR-11).

## 9. Reproduction

```
python src/sequences.py                       # window builder + alignment checks
python src/dl_model.py --sanity               # overfit check
python src/dl_search.py                       # optional, ~3 h, validation only
python src/dl_seeds.py                        # five seeds of the selected config, ~2 h
python src/dl_congestion_band.py              # congestion macro-F1 from the banded forecast
python src/export_dl_model.py                 # models/volume_gru_model.pt + model card
python src/dl_multitask.py --stage sanity     # then: search, select, seeds, summary (~3 h in total)
python run_pipeline.py --group dl             # the last four steps in order (add --include-search for the search)
```

Result files: `reports/dl_run_<tag>.json` (per run), `reports/dl_search_log.csv`,
`reports/dl_seed_results.csv`, `reports/dl_congestion_band.json`,
`reports/dl_mt_run_<tag>.json`, `reports/dl_mt_search.csv`, `reports/dl_mt_selected.json`,
`reports/dl_mt_seed_results.csv`, loss curves in `reports/figures/`.
Finished runs are skipped on a rerun; delete the matching `reports/dl_run_*.json` files to force retraining.