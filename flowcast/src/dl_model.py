"""M6 step 2 - GRU/LSTM volume forecaster trained from scratch (PRD FR-09, section 12).

Model: [window of N steps x F channels] -> GRU/LSTM -> last hidden state
       -> dropout -> concat(road embedding) -> dense -> next-window volume (z-scored).
Training: MSE, Adam, mini-batches, early stopping on validation loss (best
weights restored), learning-rate reduction on plateau, gradient clipping, seed 42.
Randomly initialised weights only - no pre-trained weights, no transfer learning.

The test slice is scored ONCE, after training, with the best-validation weights.

Usage (from flowcast/):
    python src/dl_model.py --sanity            # must overfit 512 samples first
    python src/dl_model.py                     # full run, defaults below
    python src/dl_model.py --cell lstm --hidden 128 --layers 2 --seq-len 48
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

import ml_models as m
import sequences as sq


class SeqRegressor(nn.Module):
    def __init__(self, n_feat: int, n_roads: int, hidden: int = 64, layers: int = 1,
                 dropout: float = 0.2, cell: str = "gru", emb_dim: int = 8):
        super().__init__()
        rnn = {"gru": nn.GRU, "lstm": nn.LSTM}[cell]
        self.emb = nn.Embedding(n_roads, emb_dim)
        self.rnn = rnn(n_feat, hidden, num_layers=layers, batch_first=True,
                       dropout=dropout if layers > 1 else 0.0)   # dropout BETWEEN layers
        self.drop = nn.Dropout(dropout)                          # and before the dense head
        self.head = nn.Sequential(nn.Linear(hidden + emb_dim, hidden), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor, road: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        z = torch.cat([self.drop(out[:, -1]), self.emb(road)], dim=1)
        return self.head(z).squeeze(1)


def batches(data: sq.SequenceData, s: sq.SplitIndex, order: np.ndarray, size: int):
    for i in range(0, len(order), size):
        sel = order[i:i + size]
        x = torch.from_numpy(data.windows(s.road[sel], s.g[sel]))
        road = torch.from_numpy(s.road[sel].astype(np.int64))
        y = torch.from_numpy(s.y_scaled[sel].astype(np.float32))
        yield x, road, y


@torch.no_grad()
def predict(model: nn.Module, data: sq.SequenceData, s: sq.SplitIndex, size: int = 2048):
    model.eval()
    out = [model(x, r).numpy() for x, r, _ in batches(data, s, np.arange(len(s)), size)]
    return np.concatenate(out) * data.y_std + data.y_mean          # back to vehicles / window


def mse_loss(model, data, s, size: int = 2048) -> float:
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for x, r, y in batches(data, s, np.arange(len(s)), size):
            tot += float(((model(x, r) - y) ** 2).sum()); n += len(y)
    return tot / n


def sanity_overfit(data: sq.SequenceData, args) -> None:
    """A correct model + pipeline must drive the loss near zero on a tiny training set."""
    s = data.splits["train"]
    rng = np.random.default_rng(args.seed)
    pick = np.sort(rng.choice(len(s), size=512, replace=False))
    tiny = sq.SplitIndex(**{k: getattr(s, k)[pick] for k in s.__dataclass_fields__})
    model = SeqRegressor(len(data.names), len(data.roads), hidden=args.hidden,
                         layers=1, dropout=0.0, cell=args.cell)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    first = last = None
    for epoch in range(1, 401):
        model.train()
        for x, r, y in batches(data, tiny, rng.permutation(512), 128):
            opt.zero_grad()
            loss = ((model(x, r) - y) ** 2).mean()
            loss.backward()
            opt.step()
        if epoch in (1, 50, 100, 200, 300, 400):
            cur = mse_loss(model, data, tiny)
            first = cur if first is None else first
            last = cur
            print(f"  epoch {epoch:>3}: scaled MSE {cur:.4f}")
    verdict = "PASS" if last < 0.02 and last < 0.1 * first else "FAIL"
    print(f"Sanity overfit (512 samples): {first:.4f} -> {last:.4f}  [{verdict}]")
    if verdict == "FAIL":
        raise SystemExit("Model could not overfit a tiny set - fix this before any tuning.")


def train(data: sq.SequenceData, args) -> tuple[nn.Module, dict]:
    tr, va = data.splits["train"], data.splits["val"]
    model = SeqRegressor(len(data.names), len(data.roads), args.hidden, args.layers,
                         args.dropout, args.cell)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    rng = np.random.default_rng(args.seed)
    hist = {"train": [], "val": [], "lr": []}
    best, best_state, best_ep, bad = float("inf"), None, 0, 0
    n_par = sum(p.numel() for p in model.parameters())
    print(f"{args.cell.upper()} hidden={args.hidden} layers={args.layers} dropout={args.dropout} "
          f"lr={args.lr} batch={args.batch} N={args.seq_len} params={n_par:,}")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        run, n = 0.0, 0
        for x, r, y in batches(data, tr, rng.permutation(len(tr)), args.batch):
            opt.zero_grad()
            loss = ((model(x, r) - y) ** 2).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            run += float(loss.detach()) * len(y); n += len(y)
        tr_loss, va_loss = run / n, mse_loss(model, data, va)
        sched.step(va_loss)
        lr_now = opt.param_groups[0]["lr"]
        hist["train"].append(tr_loss); hist["val"].append(va_loss); hist["lr"].append(lr_now)
        va_rmse = np.sqrt(va_loss) * data.y_std
        flag = ""
        if va_loss < best - 1e-5:
            best, best_state, best_ep, bad, flag = va_loss, copy.deepcopy(model.state_dict()), epoch, 0, " *"
        else:
            bad += 1
        print(f"  epoch {epoch:>3}  train {tr_loss:.4f}  val {va_loss:.4f} "
              f"(val RMSE {va_rmse:6.2f})  lr {lr_now:.1e}  {time.time() - t0:5.1f}s{flag}")
        if bad >= args.patience:
            print(f"  early stop: no val improvement for {args.patience} epochs")
            break
    model.load_state_dict(best_state)                      # restore best weights
    hist["best_val_loss"] = best
    hist["best_epoch"] = best_ep          # epoch of the weights actually restored
    return model, hist


def report(model, data, split: str) -> dict:
    s = data.splits[split]
    pred = predict(model, data, s)
    res = m.regression_metrics(s.y, pred, f"{args_label} {split}")
    ok = s.next_ok
    res_ok = m.regression_metrics(s.y[ok], pred[ok], f"{args_label} {split} (30-min horizon only)")
    return {"all": res, "next_ok": res_ok}


def plot_curves(hist: dict, path: Path, title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(hist["train"], label="train"); ax.plot(hist["val"], label="validation")
    ax.axvline(hist["best_epoch"] - 1, ls="--", c="grey", lw=1, label="best epoch")
    ax.set_xlabel("epoch"); ax.set_ylabel("MSE (z-scored volume)"); ax.set_title(title)
    ax.legend(); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main() -> None:
    global args_label
    p = argparse.ArgumentParser()
    p.add_argument("--seq-len", type=int, default=48)
    p.add_argument("--cell", choices=["gru", "lstm"], default="gru")
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--layers", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sanity", action="store_true")
    p.add_argument("--no-test", action="store_true",
                   help="tuning runs: never score the test slice")
    p.add_argument("--path", default=sq.PARQUET)
    p.add_argument("--tag", default="")
    args = p.parse_args()
    args_label = f"{args.cell.upper()}"

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    data, df, m5_test = sq.build_sequence_data(args.seq_len, path=args.path)
    sq.verify(data, df, m5_test, n_check=500)

    if args.sanity:
        sanity_overfit(data, args)
        return

    # Reference: persistence on the same windows (must match M5: RMSE 107.40, MAPE 16.73%)
    te = data.splits["test"]
    pers = data.raw_volume[te.road, te.g]
    print("\nReference (same test rows):")
    m.regression_metrics(te.y, pers, "persistence")

    model, hist = train(data, args)
    print(f"\nBest epoch {hist['best_epoch']} (val MSE {hist['best_val_loss']:.4f})")
    val_res = report(model, data, "val")
    test_res = None if args.no_test else report(model, data, "test")   # test: final runs only

    tag = args.tag or f"{args.cell}_h{args.hidden}_l{args.layers}_n{args.seq_len}"
    plot_curves(hist, Path(f"reports/figures/dl_curve_{tag}.png"), f"{args_label} {tag}")
    Path("models").mkdir(exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": vars(args),
                "names": data.names, "scale": data.scale, "y_mean": data.y_mean,
                "y_std": data.y_std, "roads": list(data.roads)}, f"models/dl_volume_{tag}.pt")
    Path(f"reports/dl_run_{tag}.json").write_text(json.dumps(
        {"config": vars(args), "best_epoch": hist["best_epoch"],
         "val": {k: {a: float(b) for a, b in v.items()} for k, v in val_res.items()},
         "test": None if test_res is None else
                 {k: {a: float(b) for a, b in v.items()} for k, v in test_res.items()}}, indent=2))
    print(f"\nSaved models/dl_volume_{tag}.pt, reports/figures/dl_curve_{tag}.png, "
          f"reports/dl_run_{tag}.json")
    if not args.no_test:
        print(f"XGBoost to beat (PRD 3.3): test RMSE 61.99, MAPE 9.98%")


args_label = "model"

if __name__ == "__main__":
    main()