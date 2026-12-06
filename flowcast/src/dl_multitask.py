"""M6 step 6 - multi-task GRU: next-window volume (regression) + congestion class (PRD 12.1).

Model: one shared trunk  [window] -> GRU -> last hidden state -> dropout -> concat(road embedding)
       two heads:   volume head  (dense -> 1, z-scored volume, MSE)
                    congestion head (dense -> 4 logits, class-weighted cross-entropy)
Loss = MSE_volume + lambda * CE_congestion.   Everything else (scaling, windows, split, test rows,
optimiser, early stopping, seeds) is the selected single-task configuration, unchanged.

Pre-declared rules (written BEFORE any run, so they cannot be tuned to the results):
  * lambda is chosen on VALIDATION only, from {0.1, 0.3, 1.0}, at seed 42.
  * A lambda qualifies only if its validation volume RMSE is within 1% of the single-task GRU's
    validation RMSE for the same seed (the new head must not cost volume accuracy).
  * Among qualifying lambdas, pick the highest validation congestion macro-F1.
  * If none qualifies, the experiment is reported as negative and no seeds are run.
  * The test slice is never scored during the search. Final runs score it once.
  * Early stopping monitors the validation value of the combined, weighted loss being optimised.
  * Class weights = inverse train frequency (n / (4 * count)), fit on train rows only.

Stages (each resumable; finished runs are skipped):
    python src/dl_multitask.py --stage sanity     # must overfit 512 samples (both heads)
    python src/dl_multitask.py --stage search     # 3 runs, validation only
    python src/dl_multitask.py --stage select     # applies the rule, writes the choice
    python src/dl_multitask.py --stage seeds      # 5 seeds, test scored once per seed
    python src/dl_multitask.py --stage summary    # table vs single-task GRU and M5
    add --dry-run to any stage to print the plan only
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch import nn

import dl_search as ds
import ml_models as m
import sequences as sq

ORDER = ["Free-flow", "Moderate", "Heavy", "Severe"]
LAMBDAS = [0.1, 0.3, 1.0]
VOL_TOL = 1.01                      # allowed validation-RMSE ratio vs single-task, same seed
SEARCH_SEED = 42
SEEDS = [42, 43, 44, 45, 46]
EPOCHS, PATIENCE = 60, 6            # as the single-task seed runs
REPORTS, MODELS = Path("reports"), Path("models")
CHOICE = REPORTS / "dl_mt_selected.json"


# ------------------------------------------------------------------ model
class MultiTaskGRU(nn.Module):
    def __init__(self, n_feat: int, n_roads: int, hidden: int = 64, layers: int = 1,
                 dropout: float = 0.2, cell: str = "gru", n_cls: int = 4, emb_dim: int = 8):
        super().__init__()
        rnn = {"gru": nn.GRU, "lstm": nn.LSTM}[cell]
        self.emb = nn.Embedding(n_roads, emb_dim)
        self.rnn = rnn(n_feat, hidden, num_layers=layers, batch_first=True,
                       dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)

        def head(n_out: int) -> nn.Sequential:
            return nn.Sequential(nn.Linear(hidden + emb_dim, hidden), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, n_out))
        self.vol_head, self.cls_head = head(1), head(n_cls)

    def forward(self, x: torch.Tensor, road: torch.Tensor):
        out, _ = self.rnn(x)
        z = torch.cat([self.drop(out[:, -1]), self.emb(road)], dim=1)
        return self.vol_head(z).squeeze(1), self.cls_head(z)


# ------------------------------------------------------------------ data helpers
def class_labels(data: sq.SequenceData, df: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per split: (int class label 0..3, half-capacity) for every sample, in sample order."""
    out = {}
    cols = ["road_id", "timestamp", "road_capacity", "target_congestion_next"]
    for name, s in data.splits.items():
        keys = pd.DataFrame({"road_id": data.roads[s.road],
                             "timestamp": pd.to_datetime(s.ts).astype(df["timestamp"].dtype)})
        mg = keys.merge(df[cols], on=["road_id", "timestamp"], how="left", validate="one_to_one")
        assert len(mg) == len(s), f"{name}: label merge changed the row count"
        y = mg["target_congestion_next"].astype(str).map({c: i for i, c in enumerate(ORDER)})
        assert y.notna().all(), f"{name}: missing or unknown congestion labels"
        out[name] = (y.to_numpy(np.int64), 0.5 * mg["road_capacity"].to_numpy(float))
    return out


def mt_batches(data, s, yc, order, size):
    for i in range(0, len(order), size):
        sel = order[i:i + size]
        yield (torch.from_numpy(data.windows(s.road[sel], s.g[sel])),
               torch.from_numpy(s.road[sel].astype(np.int64)),
               torch.from_numpy(s.y_scaled[sel].astype(np.float32)),
               torch.from_numpy(yc[sel]))


def class_weights(ytr: np.ndarray) -> torch.Tensor:
    cnt = np.bincount(ytr, minlength=len(ORDER)).astype(np.float64)
    assert (cnt > 0).all(), "a congestion class is absent from the training rows"
    return torch.tensor(len(ytr) / (len(ORDER) * cnt), dtype=torch.float32)


def band_idx(vol: np.ndarray, cap: np.ndarray) -> np.ndarray:
    vc = vol / cap
    return np.select([vc < 0.5, vc < 0.8, vc < 1.0], [0, 1, 2], default=3)


@torch.no_grad()
def forward_all(model, data, s, yc, size: int = 2048):
    model.eval()
    v, lg = [], []
    for x, r, _, _ in mt_batches(data, s, yc, np.arange(len(s)), size):
        a, b = model(x, r)
        v.append(a.numpy()); lg.append(b.numpy())
    return np.concatenate(v).astype(np.float64) * data.y_std + data.y_mean, np.concatenate(lg)


def combined_loss(vol, lg, s, yc, data, w, lam) -> tuple[float, float, float]:
    mse = float(np.mean(((vol - s.y) / data.y_std) ** 2))
    ce = float(F.cross_entropy(torch.from_numpy(np.array(lg)), torch.from_numpy(np.array(yc)), weight=w))
    return mse + lam * ce, mse, ce


def evaluate(model, data, s, yc, cap, label: str) -> dict:
    vol, lg = forward_all(model, data, s, yc)
    reg = m.regression_metrics(s.y, vol, label)
    pred = lg.argmax(1)
    labs = list(range(len(ORDER)))
    res = {k: float(reg[k]) for k in ("rmse", "mae", "mape", "r2")}
    res["macro_f1"] = float(f1_score(yc, pred, labels=labs, average="macro", zero_division=0))
    res["accuracy"] = float(accuracy_score(yc, pred))
    res["macro_f1_30min"] = float(f1_score(yc[s.next_ok], pred[s.next_ok], labels=labs,
                                           average="macro", zero_division=0))
    res["macro_f1_band"] = float(f1_score(yc, band_idx(vol, cap), labels=labs,
                                          average="macro", zero_division=0))
    res["f1_per_class"] = f1_score(yc, pred, labels=labs, average=None, zero_division=0).tolist()
    print(f"  {label}: head macro-F1 {res['macro_f1']:.4f}  accuracy {res['accuracy']:.4f}  "
          f"(banded own volume: {res['macro_f1_band']:.4f})")
    return res


# ------------------------------------------------------------------ training
def train(data, lab, base: dict, lam: float, seed: int, epochs: int, patience: int):
    tr, va = data.splits["train"], data.splits["val"]
    ytr, yva = lab["train"][0], lab["val"][0]
    torch.manual_seed(seed); np.random.seed(seed)
    model = MultiTaskGRU(len(data.names), len(data.roads), base["hidden"], base["layers"],
                         base["dropout"], base["cell"])
    opt = torch.optim.Adam(model.parameters(), lr=base["lr"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    rng = np.random.default_rng(seed)
    w = class_weights(ytr)
    print(f"  class weights (train): {dict(zip(ORDER, np.round(w.numpy(), 3).tolist()))}  lambda={lam}")
    hist = {"train": [], "val": [], "val_mse": [], "val_ce": []}
    best, best_state, best_ep, bad = float("inf"), None, 0, 0
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        run, n = 0.0, 0
        for x, r, yv, yc in mt_batches(data, tr, ytr, rng.permutation(len(tr)), base["batch"]):
            opt.zero_grad()
            pv, lg = model(x, r)
            loss = ((pv - yv) ** 2).mean() + lam * F.cross_entropy(lg, yc, weight=w)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            run += float(loss.detach()) * len(yv); n += len(yv)
        vol, lg = forward_all(model, data, va, yva)
        va_loss, va_mse, va_ce = combined_loss(vol, lg, va, yva, data, w, lam)
        sched.step(va_loss)
        hist["train"].append(run / n); hist["val"].append(va_loss)
        hist["val_mse"].append(va_mse); hist["val_ce"].append(va_ce)
        flag = ""
        if va_loss < best - 1e-5:
            best, best_state, best_ep, bad, flag = va_loss, copy.deepcopy(model.state_dict()), epoch, 0, " *"
        else:
            bad += 1
        print(f"  epoch {epoch:>3}  train {run / n:.4f}  val {va_loss:.4f} "
              f"(mse {va_mse:.4f}, ce {va_ce:.4f}, vol RMSE {np.sqrt(va_mse) * data.y_std:6.2f})  "
              f"lr {opt.param_groups[0]['lr']:.1e}  {time.time() - t0:5.1f}s{flag}")
        if bad >= patience:
            print(f"  early stop: no val improvement for {patience} epochs")
            break
    model.load_state_dict(best_state)
    hist["best_epoch"], hist["best_val_loss"] = best_ep, best
    return model, hist


def sanity(data, lab, base: dict) -> None:
    """Both heads must be able to overfit a tiny set; otherwise nothing downstream is trustworthy."""
    s, yc_all = data.splits["train"], lab["train"][0]
    rng = np.random.default_rng(SEARCH_SEED)
    pick = np.sort(rng.choice(len(s), size=512, replace=False))
    tiny = sq.SplitIndex(**{k: getattr(s, k)[pick] for k in s.__dataclass_fields__})
    yc = yc_all[pick]
    torch.manual_seed(SEARCH_SEED)
    model = MultiTaskGRU(len(data.names), len(data.roads), base["hidden"], 1, 0.0, base["cell"])
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for epoch in range(1, 401):
        model.train()
        for x, r, yv, c in mt_batches(data, tiny, yc, rng.permutation(512), 128):
            opt.zero_grad()
            pv, lg = model(x, r)
            (((pv - yv) ** 2).mean() + F.cross_entropy(lg, c)).backward()
            opt.step()
        if epoch in (1, 100, 200, 400):
            vol, lg = forward_all(model, data, tiny, yc)
            mse = float(np.mean(((vol - tiny.y) / data.y_std) ** 2))
            acc = float((lg.argmax(1) == yc).mean())
            print(f"  epoch {epoch:>3}: scaled MSE {mse:.4f}   class accuracy {acc:.3f}")
    ok = mse < 0.02 and acc > 0.97
    print(f"Sanity overfit (512 samples): MSE {mse:.4f}, accuracy {acc:.3f}  [{'PASS' if ok else 'FAIL'}]")
    if not ok:
        raise SystemExit("A head could not overfit a tiny set - fix this before any search.")


# ------------------------------------------------------------------ stages
def tag_for(base: dict, lam: float, seed: int, final: bool) -> str:
    return f"mt_{ds.tag_of(base)}_lam{lam:g}_" + (f"s{seed}" if final else f"search_s{seed}")


def run_json(tag: str) -> Path:
    return REPORTS / f"dl_mt_run_{tag}.json"


def save_run(tag, model, hist, base, lam, seed, val_res, test_res, data) -> None:
    MODELS.mkdir(exist_ok=True); REPORTS.mkdir(exist_ok=True)
    cfg = {**base, "lam": lam, "seed": seed}
    torch.save({"state_dict": model.state_dict(), "config": cfg, "names": data.names,
                "scale": data.scale, "y_mean": data.y_mean, "y_std": data.y_std,
                "roads": list(data.roads), "order": ORDER}, MODELS / f"dl_mt_{tag}.pt")
    run_json(tag).write_text(json.dumps(
        {"config": cfg, "best_epoch": hist["best_epoch"], "val": val_res, "test": test_res,
         "val_curve": hist["val"]}, indent=2))


def do_run(data, lab, base, lam, seed, final: bool) -> dict:
    tag = tag_for(base, lam, seed, final)
    f = run_json(tag)
    if f.exists():
        print(f"{tag}: done, skipping"); return json.loads(f.read_text())
    print(f"\n=== {tag} ===")
    te, cap_te = data.splits["test"], lab["test"][1]
    search_tag = tag_for(base, lam, seed, False)
    ck_path = MODELS / f"dl_mt_{search_tag}.pt"
    if final and run_json(search_tag).exists() and ck_path.exists():
        # Same config and seed as the finished validation-only search run: its best weights ARE
        # this run's weights (training is deterministic given the seed), so score test once here.
        ck = torch.load(ck_path, weights_only=False)
        assert ck["names"] == data.names and abs(ck["y_mean"] - data.y_mean) < 1e-6
        model = MultiTaskGRU(len(data.names), len(data.roads), base["hidden"], base["layers"],
                             base["dropout"], base["cell"])
        model.load_state_dict(ck["state_dict"])
        hist = {"best_epoch": json.loads(run_json(search_tag).read_text())["best_epoch"],
                "val": json.loads(run_json(search_tag).read_text())["val_curve"]}
        print(f"  reusing the validation-only search checkpoint {search_tag} (same seed/config)")
    else:
        model, hist = train(data, lab, base, lam, seed, EPOCHS, PATIENCE)
    print(f"\nBest epoch {hist['best_epoch']}")
    val_res = evaluate(model, data, data.splits["val"], lab["val"][0], lab["val"][1], "val")
    test_res = evaluate(model, data, te, lab["test"][0], cap_te, "test") if final else None
    save_run(tag, model, hist, base, lam, seed, val_res, test_res, data)
    return json.loads(run_json(tag).read_text())


def single_task_val_rmse(seed: int) -> float:
    t = pd.read_csv(REPORTS / "dl_seed_results.csv")
    return float(t.loc[t["seed"] == seed, "val_rmse"].iloc[0])


def stage_select() -> dict:
    base = ds.best_config(ds.load_runs())
    ref = single_task_val_rmse(SEARCH_SEED)
    rows = []
    for lam in LAMBDAS:
        f = run_json(tag_for(base, lam, SEARCH_SEED, False))
        if not f.exists():
            raise SystemExit(f"missing search run for lambda={lam}; run --stage search first")
        v = json.loads(f.read_text())["val"]
        rows.append({"lambda": lam, "val_rmse": v["rmse"], "val_macro_f1": v["macro_f1"],
                     "val_macro_f1_band": v["macro_f1_band"],
                     "rmse_ratio": v["rmse"] / ref, "qualifies": v["rmse"] <= VOL_TOL * ref})
    t = pd.DataFrame(rows)
    t.to_csv(REPORTS / "dl_mt_search.csv", index=False)
    print(f"\nSingle-task GRU validation RMSE (seed {SEARCH_SEED}): {ref:.3f}   "
          f"(limit {VOL_TOL:.2f}x = {VOL_TOL * ref:.3f})")
    print(t.round(4).to_string(index=False))
    q = t[t["qualifies"]]
    if q.empty:
        choice = {"selected": None, "reason": "no lambda keeps validation RMSE within 1% of single-task"}
        print("\nNo lambda qualifies: the congestion head costs volume accuracy at every weight. "
              "Report as negative; no seeds will run.")
    else:
        best = q.sort_values("val_macro_f1", ascending=False).iloc[0]
        choice = {"selected": float(best["lambda"]), "val_macro_f1": float(best["val_macro_f1"]),
                  "val_rmse": float(best["val_rmse"]), "reference_val_rmse": ref}
        print(f"\nSelected on validation: lambda = {best['lambda']:g}  "
              f"(val macro-F1 {best['val_macro_f1']:.4f}, val RMSE {best['val_rmse']:.3f})")
    CHOICE.write_text(json.dumps(choice, indent=2))
    return choice


def stage_summary() -> None:
    base = ds.best_config(ds.load_runs())
    choice = json.loads(CHOICE.read_text())
    lam = choice["selected"]
    rows = []
    for sd in SEEDS:
        f = run_json(tag_for(base, lam, sd, True))
        if f.exists():
            t = json.loads(f.read_text())["test"]
            rows.append({"seed": sd, **{k: t[k] for k in
                         ("rmse", "mape", "macro_f1", "macro_f1_band", "macro_f1_30min", "accuracy")}})
    if not rows:
        print("no finished seed runs yet"); return
    df = pd.DataFrame(rows)
    df.to_csv(REPORTS / "dl_mt_seed_results.csv", index=False)
    print(f"\nMulti-task GRU, lambda={lam:g}, {len(df)} seeds (test):")
    print(df.round(4).to_string(index=False))
    print("\n                 mean      std")
    for c in ("rmse", "mape", "macro_f1", "macro_f1_band", "macro_f1_30min"):
        print(f"{c:<16}{df[c].mean():9.4f} {df[c].std(ddof=1) if len(df) > 1 else float('nan'):8.4f}")
    st = pd.read_csv(REPORTS / "dl_seed_results.csv").set_index("seed")
    band = pd.DataFrame(json.loads((REPORTS / "dl_congestion_band.json").read_text())["seeds"]).set_index("seed")
    both = [s for s in df["seed"] if s in st.index and s in band.index]
    if both:
        d = df.set_index("seed").loc[both]
        print(f"\nPaired with the single-task GRU on the same seeds {both}:")
        print(f"  volume RMSE   multi-task {d['rmse'].mean():.2f}  single-task {st.loc[both, 'test_rmse'].mean():.2f}")
        print(f"  congestion F1 head {d['macro_f1'].mean():.4f}  | multi-task's own banded volume "
              f"{d['macro_f1_band'].mean():.4f}  | single-task banded {band.loc[both, 'macro_f1'].mean():.4f}")
    print("\nReference (test): M5 Random Forest 0.7520 | M5 XGBoost-banded 0.7568 | PRD target 0.80")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["sanity", "search", "select", "seeds", "summary"])
    p.add_argument("--path", default=sq.PARQUET)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    if args.stage == "select":
        stage_select(); return
    if args.stage == "summary":
        stage_summary(); return

    base = ds.best_config(ds.load_runs())
    print(f"Single-task configuration (selected on validation): {ds.tag_of(base)}")
    if args.stage == "seeds":
        choice = json.loads(CHOICE.read_text()) if CHOICE.exists() else None
        if not choice or choice["selected"] is None:
            raise SystemExit("no selected lambda: run --stage search, then --stage select "
                             "(and note: 'select' may report that none qualifies)")
        plan = [(choice["selected"], sd, True) for sd in SEEDS]
    else:
        plan = [(lam, SEARCH_SEED, False) for lam in LAMBDAS]
    if args.dry_run:
        for lam, sd, fin in plan:
            tag = tag_for(base, lam, sd, fin)
            print(f"  {'DONE ' if run_json(tag).exists() else 'TODO '} {tag}")
        return

    data, df, m5_test = sq.build_sequence_data(base["seq_len"], path=args.path)
    sq.verify(data, df, m5_test, n_check=500)
    lab = class_labels(data, df)
    print("Label counts (train / val / test): " + " | ".join(
        f"{n}: " + ",".join(str(int(c)) for c in np.bincount(lab[n][0], minlength=4))
        for n in ("train", "val", "test")))
    if args.stage == "sanity":
        sanity(data, lab, base); return
    for lam, sd, fin in plan:
        do_run(data, lab, base, lam, sd, fin)
    print("\nDone. Next: " + ("python src/dl_multitask.py --stage select" if args.stage == "search"
                              else "python src/dl_multitask.py --stage summary"))


if __name__ == "__main__":
    main()