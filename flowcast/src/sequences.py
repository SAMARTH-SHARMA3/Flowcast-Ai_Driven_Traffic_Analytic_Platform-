"""M6 step 1 - gap-aware sequence windows for the LSTM/GRU (PRD 12.2).

What it builds
--------------
* Every road is placed on the FULL 30-minute grid (7,248 steps). A missing
  sensor window becomes a gap step: its features are carried forward from the
  last real observation and an extra channel `observed` is 0 there, so the
  network can see that the step is not a real reading.
* A sample is one M5 row t on one road. Input = the previous N grid steps
  ending at t (never beyond t). Target = M5's `target_volume_next` for that
  row (the next recorded window, exactly as M5 defines it).
* Split rule = M5's rule: a row belongs to train/val/test by its OWN timestamp,
  with M5's cutoffs (computed after dropping rows without a target, as in M5).
  Windows of val/test samples may reach back into earlier splits - that is past
  data, not leakage.
* Scaling is fit on TRAIN rows only: min-max for bounded columns (occupancy,
  visibility, pct_*), z-score for other continuous columns, binary and sin/cos
  columns left as they are (PRD section 10.1). The target is z-scored on train.
* Lag and rolling columns are NOT per-step inputs: the window supplies that
  history. `road_id_encoded` is returned separately for an embedding.

Memory: the (road, time, feature) grid is ~45 MB; windows are gathered on
demand with windows(), nothing is materialised per sample.

Run:  python src/sequences.py [--seq-len 48]
"""
from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import ml_models as m

logger = logging.getLogger("sequences")

TARGET = "target_volume_next"
PARQUET = "data/processed/flowcast_features.parquet"
STEP = pd.Timedelta(minutes=30)
BOUNDED = {"occupancy", "visibility"}          # plus every pct_* column


@dataclass
class SplitIndex:
    road: np.ndarray        # (n,) road index of each sample
    g: np.ndarray           # (n,) grid position of the window's LAST step
    ts: np.ndarray          # (n,) timestamp of the last step (datetime64)
    y: np.ndarray           # (n,) target, raw units
    y_scaled: np.ndarray    # (n,) target, z-scored with train stats
    next_ok: np.ndarray     # (n,) True if the target is exactly 30 min ahead
    n_filled: np.ndarray    # (n,) gap steps inside the window

    def __len__(self):
        return len(self.y)


@dataclass
class SequenceData:
    seq_len: int
    feats: np.ndarray                 # (R, T, F) scaled, float32; last channel = observed
    names: list[str]
    roads: np.ndarray                 # (R,) road_id values
    road_code: np.ndarray             # (R,) road_id_encoded per road (for an embedding)
    grid_ts: pd.DatetimeIndex         # (T,)
    raw_volume: np.ndarray            # (R, T) unscaled traffic_volume, NaN at gaps (for checks)
    scale: dict[str, tuple]           # name -> (kind, a, b);  x' = (x - a) / b
    y_mean: float
    y_std: float
    splits: dict[str, SplitIndex] = field(default_factory=dict)

    def windows(self, road: np.ndarray, g: np.ndarray) -> np.ndarray:
        """(B, N, F) windows ending at grid position g (inclusive) of each road."""
        steps = np.arange(-self.seq_len + 1, 1)
        return self.feats[road[:, None], g[:, None] + steps]


def channel_columns(df: pd.DataFrame, target: str) -> list[str]:
    """M5's feature rules for the target, minus lag/rolling columns and the road code."""
    cols = m.get_feature_columns(df, target)
    return [c for c in cols
            if "_lag_" not in c and "_rolling_" not in c and c != "road_id_encoded"]


def _fit_scale(train_vals: np.ndarray, names: list[str]) -> dict[str, tuple]:
    scale = {}
    for j, c in enumerate(names):
        v = train_vals[:, j]
        v = v[~np.isnan(v)]
        if set(np.unique(v).tolist()) <= {0.0, 1.0} or c.endswith(("_sin", "_cos")):
            scale[c] = ("none", 0.0, 1.0)
        elif c in BOUNDED or c.startswith("pct_"):
            lo, hi = float(v.min()), float(v.max())
            scale[c] = ("minmax", lo, (hi - lo) or 1.0)
        else:
            sd = float(v.std())
            scale[c] = ("zscore", float(v.mean()), sd or 1.0)
    return scale


def build_sequence_data(seq_len: int = 48, target: str = TARGET,
                        path: str = PARQUET) -> tuple[SequenceData, pd.DataFrame, pd.DataFrame]:
    """Returns (data, df, m5_test): df = M5 frame with targets, m5_test = M5's test rows."""
    df = pd.read_parquet(path)
    df = m.add_forecast_targets(df)                       # sorted by road_id, timestamp
    names = channel_columns(df, target)

    # ---- place every road on the full 30-minute grid ------------------------------
    t0 = df["timestamp"].min()
    delta = df["timestamp"] - t0
    assert (delta % STEP == pd.Timedelta(0)).all(), "timestamps are not on the 30-min grid"
    g_all = (delta // STEP).to_numpy().astype(np.int64)
    grid_ts = pd.date_range(t0, df["timestamp"].max(), freq=STEP)
    T = len(grid_ts)

    roads = np.sort(df["road_id"].unique())
    ridx = pd.Index(roads).get_indexer(df["road_id"])
    R, F = len(roads), len(names)
    key = ridx.astype(np.int64) * T + g_all
    assert np.unique(key).size == len(key), "duplicate (road, timestamp) rows"

    values = df[names].to_numpy(dtype=np.float32)
    road_code = (df.groupby("road_id")["road_id_encoded"].first().reindex(roads).to_numpy())

    # ---- M5's split: cutoffs after dropping rows with no target --------------------
    has_target = df[target].notna().to_numpy()
    df_t = df[has_target]
    train_df, val_df, test_df = m.time_based_split(df_t)
    val_start, test_start = val_df["timestamp"].min(), test_df["timestamp"].min()
    ts_all = df["timestamp"]

    # ---- scale (train rows only), then build the grid -----------------------------
    train_rows = (ts_all < val_start).to_numpy()
    scale = _fit_scale(values[train_rows], names)
    scaled = values.copy()
    for j, c in enumerate(names):
        _, a, b = scale[c]
        scaled[:, j] = (values[:, j] - a) / b

    grid = np.full((R, T, F), np.nan, dtype=np.float32)
    grid[ridx, g_all] = scaled
    obs = np.zeros((R, T), dtype=bool)
    obs[ridx, g_all] = True
    vol_j = names.index("traffic_volume")
    raw_volume = np.full((R, T), np.nan, dtype=np.float32)
    raw_volume[ridx, g_all] = values[:, vol_j]

    for r in range(R):                                    # carry the last real value forward
        grid[r] = pd.DataFrame(grid[r]).ffill().to_numpy(dtype=np.float32)
    feats = np.concatenate([grid, obs[..., None].astype(np.float32)], axis=2)
    names_out = names + ["observed"]

    # ---- which samples have a complete window? ------------------------------------
    bad = np.isnan(feats).any(axis=2)                                   # (R, T)
    bad_c = np.concatenate([np.zeros((R, 1), np.int64), np.cumsum(bad, axis=1)], axis=1)
    gap_c = np.concatenate([np.zeros((R, 1), np.int64), np.cumsum(~obs, axis=1)], axis=1)

    nxt_ts = df.groupby("road_id")["timestamp"].shift(-1)
    next_ok_all = ((nxt_ts - ts_all) == STEP).to_numpy()

    y_all = df[target].to_numpy(dtype=np.float64)
    in_split = {
        "train": (ts_all < val_start).to_numpy(),
        "val": ((ts_all >= val_start) & (ts_all < test_start)).to_numpy(),
        "test": (ts_all >= test_start).to_numpy(),
    }
    first = g_all + 1 - seq_len
    full_window = first >= 0
    first_c = np.where(full_window, first, 0)
    window_ok = full_window & ((bad_c[ridx, g_all + 1] - bad_c[ridx, first_c]) == 0)
    n_filled_all = gap_c[ridx, g_all + 1] - gap_c[ridx, first_c]

    train_ok = in_split["train"] & has_target & window_ok
    y_mean = float(y_all[train_ok].mean())
    y_std = float(y_all[train_ok].std())

    data = SequenceData(seq_len=seq_len, feats=feats, names=names_out, roads=roads,
                        road_code=road_code, grid_ts=grid_ts, raw_volume=raw_volume,
                        scale=scale, y_mean=y_mean, y_std=y_std)
    for name, in_s in in_split.items():
        sel = np.where(in_s & has_target & window_ok)[0]
        data.splits[name] = SplitIndex(
            road=ridx[sel], g=g_all[sel], ts=ts_all.to_numpy()[sel], y=y_all[sel],
            y_scaled=(y_all[sel] - y_mean) / y_std, next_ok=next_ok_all[sel],
            n_filled=n_filled_all[sel])
    return data, df, test_df


def verify(data: SequenceData, df: pd.DataFrame, m5_test: pd.DataFrame,
           n_check: int = 3000, seed: int = 42) -> None:
    """Hard checks (assert) plus a printed hand-check. Raises on any violation."""
    N = data.seq_len
    rng = np.random.default_rng(seed)
    name_j = {c: j for j, c in enumerate(data.names)}

    # 1. test parity with M5
    t = data.splits["test"]
    ours = set(zip(data.roads[t.road], pd.to_datetime(t.ts)))
    m5 = set(zip(m5_test["road_id"], m5_test["timestamp"]))
    assert ours == m5, f"test rows differ from M5: ours {len(ours)} vs M5 {len(m5)}"

    # 2. scaler statistics come from train rows only
    j = name_j["traffic_volume"]
    kind, a, b = data.scale["traffic_volume"]
    train_end = data.splits["val"].ts.min()
    train_vol = df.loc[df["timestamp"] < train_end, "traffic_volume"].to_numpy(np.float64)
    assert abs(a - train_vol.mean()) < 1e-3 * max(1, abs(a)), "volume mean not from train rows"

    for split, s in data.splits.items():
        if len(s) == 0:
            continue
        pick = rng.choice(len(s), size=min(n_check, len(s)), replace=False)
        for k in pick:
            r, g = int(s.road[k]), int(s.g[k])
            # 3. window ends exactly at the sample time; nothing reaches forward
            assert data.grid_ts[g] == pd.Timestamp(s.ts[k]), "last step != sample timestamp"
            assert g - N + 1 >= 0
            # 4. observed steps hold the real reading of THIS road at THAT time
            w = data.windows(np.array([r]), np.array([g]))[0]       # (N, F)
            obs = w[:, -1] == 1.0
            assert obs[-1], "the sample row itself must be observed"
            raw = data.raw_volume[r, g - N + 1: g + 1]
            assert np.allclose(raw[obs] * 0 + (w[obs, name_j["traffic_volume"]] * b + a),
                               raw[obs], rtol=1e-4, atol=1e-2), "scaled volume != raw volume"
            assert np.isnan(raw[~obs]).all(), "gap step must have no raw reading"
            # 5. one road per window: the static capacity channel is constant
            if "road_capacity" in name_j:
                assert np.ptp(w[:, name_j["road_capacity"]]) == 0, "window mixes roads"
            # 6. target = raw volume of the next RECORDED window of the same road
            nxt = g + 1 + int(np.argmax(~np.isnan(data.raw_volume[r, g + 1:])))
            assert np.isclose(data.raw_volume[r, nxt], s.y[k], atol=1e-3), "target misaligned"
            assert (nxt == g + 1) == bool(s.next_ok[k]), "next_ok flag wrong"
            # 7. gap bookkeeping
            assert int((~obs).sum()) == int(s.n_filled[k])
    print("verify: all hard checks passed")

    # printed hand-check (3 test samples: ordinary, with a gap in the window, off-grid target)
    s = data.splits["test"]
    picks = {"ordinary": np.where((s.n_filled == 0) & s.next_ok)[0],
             "gap inside window": np.where(s.n_filled > 0)[0],
             "target 60+ min ahead": np.where(~s.next_ok)[0]}
    print("\nHand-check (compare with the parquet):")
    for label, idx in picks.items():
        if len(idx) == 0:
            continue
        k = int(idx[len(idx) // 2]); r, g = int(s.road[k]), int(s.g[k])
        nxt = g + 1 + int(np.argmax(~np.isnan(data.raw_volume[r, g + 1:])))
        print(f"  [{label}] road {data.roads[r]}  window {data.grid_ts[g - N + 1]} -> "
              f"{data.grid_ts[g]}  filled steps {int(s.n_filled[k])}\n"
              f"      volume at last step = {data.raw_volume[r, g]:.0f}   "
              f"target = {s.y[k]:.0f} (recorded at {data.grid_ts[nxt]}, "
              f"{(nxt - g) * 30} min ahead)")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--seq-len", type=int, default=48)
    p.add_argument("--path", default=PARQUET)
    args = p.parse_args()

    data, df, m5_test = build_sequence_data(args.seq_len, path=args.path)
    R, T, F = data.feats.shape
    print(f"\nGrid: {R} roads x {T} steps x {F} channels "
          f"({data.feats.nbytes / 1e6:.0f} MB), window N={data.seq_len}")
    print("Scaling kinds:", {k: sum(v[0] == k for v in data.scale.values())
                             for k in ("zscore", "minmax", "none")})
    for name, s in data.splits.items():
        print(f"  {name:<5} samples {len(s):>7}   target 30 min ahead: {s.next_ok.mean():.1%}   "
              f"windows with a gap: {(s.n_filled > 0).mean():.1%}")
    print(f"  M5 reference (after lag drop): train 122,491 / val 26,483 / test 26,502")
    verify(data, df, m5_test)


if __name__ == "__main__":
    main()