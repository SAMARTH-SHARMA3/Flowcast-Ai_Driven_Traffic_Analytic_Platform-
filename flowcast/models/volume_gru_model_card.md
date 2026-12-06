# Model card - volume sequence forecaster (GRU)

**File:** `models/volume_gru_model.pt` | **Run:** `gru_h64_l1_n48_d0.1_s42` | **PRD:** FR-09, FR-12, section 12

## What it predicts
Next 30-minute-window traffic volume (vehicles per window) for one road segment, from the
previous 48 windows (24 h) of that segment. Randomly initialised, trained from
scratch (no pre-trained weights).

## Architecture and training
GRU, hidden 64, 1 layer(s), dropout 0.1 before the dense head,
8-dim road embedding concatenated to the last hidden state, dense head -> volume.
26,633 parameters. MSE on z-scored volume, Adam (lr 0.001, ReduceLROnPlateau x0.5,
patience 2), batch 256, gradient clipping 1.0, early stopping on validation loss
(patience 6, best weights restored; best epoch 39), seed 42.

## Data and windowing
* Chronological split as in M5: train rows to 2025-04-16 15:30, validation 2025-04-16 16:00 to
  2025-05-09 07:00, test 2025-05-09 07:30 to 2025-05-31 23:00 (26,502 test rows, identical to M5).
* Each road is placed on the full 30-min grid. A missing sensor window is carried forward from
  the last real reading and flagged by the `observed` channel (about 2.5% of windows are missing;
  about 70% of 48-step windows contain at least one).
* Scaling fitted on training rows only: min-max for bounded columns (occupancy, visibility,
  pct_*), z-score for other continuous columns, binary and sin/cos columns unscaled.
  Target z-scored; predictions are un-scaled with `y_mean`, `y_std`.
* Per-step channels (47): `latitude`, `longitude`, `traffic_volume`, `avg_speed`, `occupancy`, `travel_time`, `accident_count`, `signal_timing`, `road_capacity`, `traffic_volume_is_outlier`, `avg_speed_is_outlier`, `occupancy_is_outlier`, `hour`, `day_of_week`, `pct_2w`, `pct_car`, `pct_lcv`, `pct_hcv`, `temperature`, `rainfall`, `visibility`, `public_holiday`, `event_flag`, `roadwork_flag`, `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `is_weekend`, `is_rush_hour`, `rain_flag`, `low_visibility_flag`, `holiday_peak_interaction`, `days_to_event`, `weather_Clear`, `weather_Cloudy`, `weather_Fog`, `weather_Rain`, `temp_Cold`, `temp_Hot`, `temp_Mild`, `congestion_Free-flow`, `congestion_Heavy`, `congestion_Moderate`, `congestion_Severe`, `accident_flag`, `observed`.
  Lag and rolling columns are not used; v_c_ratio, capacity_headroom and vehicle_count are
  excluded, as in M5, to avoid near-duplicates of current volume.

## Performance (volume, test set)
| Model | RMSE | MAE | MAPE | R2 |
|---|---|---|---|---|
| **This model (seed 42)** | 56.70 | 38.35 | 9.23% | 0.9613 |
| Same config, 5 seeds (mean +/- std) | 57.35 +/- 0.86 | 38.83 +/- 0.65 | 9.35 +/- 0.24% | 0.960 |
| XGBoost (M5 best classical) | 61.99 | 41.81 | 9.98% | 0.9537 |

Validation (seed 42): RMSE 54.97, MAPE 9.10%. On the rows whose target is
exactly 30 minutes ahead (97.4% of test): RMSE 55.52. 5 of 5 seeds beat XGBoost on test RMSE and 5 of 5 on test MAPE (PRD 3.3).

## Congestion from this model's forecast
Banding the next-window volume forecast with V/C = volume / (0.5 x road_capacity) (<0.5 Free-flow, <0.8 Moderate, <1.0 Heavy, else Severe) gives test macro-F1 **0.7636 +/- 0.0027** over 5 seeds (PRD target 0.80 not met; M5 Random Forest classifier 0.7520).

## Intended use
Near-term (30-minute-ahead) volume forecast per segment for the dashboard.

## Limitations
* One chronological test window of about three weeks, January-May 2025, 25 segments; seasonal
  and out-of-corridor performance is untested.
* The deployed seed was chosen on validation among 5 seeds; the five-seed mean is the
  fair estimate of expected error.
* About 2.6% of M5-style targets are 60-90 min ahead (missing next window); error on those rows
  is higher. At gap steps the sin/cos time encodings are carried forward, not recomputed.
* No uncertainty estimate (PRD FR-11, Should) is produced.
* Needs 48 steps of history per segment; inputs must be built with the same scaling, channel
  order and gap rule as `src/sequences.py`.

## Loading
```python
import torch, sys; sys.path.insert(0, "src")
import dl_model as dm
ck = torch.load("models/volume_gru_model.pt", weights_only=False)
c = ck["config"]
model = dm.SeqRegressor(len(ck["names"]), len(ck["roads"]), c["hidden"], c["layers"], c["dropout"], c["cell"])
model.load_state_dict(ck["state_dict"]); model.eval()
# x: (batch, 48, 47) float32 scaled windows; road: (batch,) int index into ck["roads"]
# volume = model(x, road).detach().numpy() * ck["y_std"] + ck["y_mean"]
```
Built with: python 3.13.9, torch 2.15.0+cpu, numpy 2.5.4, pandas 3.1.1.
