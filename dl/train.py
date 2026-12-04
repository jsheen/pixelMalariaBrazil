"""Train the transformer forecaster as a hold-out, like the INLA hold-out fits, and predict the test year.

    python dl/train.py --panel ~/pixelMalariaBrazil_secrets/dl/panel_train2023.npz --out results/dl/train2023

Two stages, so the test year is never used for any choice:
  1. fit on target months in years < VAL_YEAR (default TRAIN_END), stop early on VAL_YEAR's likelihood
  2. refit from scratch on years <= TRAIN_END for the best number of epochs, then predict TRAIN_END + 1
(--no-refit skips stage 2 and predicts with the stage-1 model.)

Outputs in OUT/ (named as the INLA hold-out outputs, so app/prepare_app_data.R reads them):
  holdout_<year>/All_predictions.csv.gz   unique_id, state_name, year, month, cases, cases_lag1,
                                          expected, eta (= log mu), p0      <- holds case counts: keep local
  All_locality_hyperpar.csv               NB size and the mean zero-probability, in INLA's layout
  locality_embedding.csv.gz               the learned locality vectors (no case counts)
  model.pt, history.csv, run.json
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from model import Forecaster, hurdle_mean, hurdle_nll


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Panel:
    """The whole panel on the device; batches are gathered by index, so there is no data loader."""

    def __init__(self, path, window, device):
        z = np.load(path)
        self.meta = json.loads(Path(path).with_suffix(".json").read_text())
        self.ids, self.year, self.month = z["ids"], z["year"], z["month"]
        self.X = torch.from_numpy(z["X"]).to(device)
        self.cases = torch.from_numpy(z["cases"]).to(device)
        self.logc = torch.log1p(self.cases)
        self.state = torch.from_numpy(z["state_idx"]).long().to(device)
        self.moy = torch.from_numpy(z["month"] - 1).long().to(device)
        self.uf = z["uf"]
        self.window, self.device = window, device
        self.offs = torch.arange(-window, 1, device=device)
        self.n_loc, self.n_t, self.n_feat = self.X.shape

    def pairs(self, years):
        """All (locality, month) targets whose month falls in `years` and has a full history window."""
        t = np.where(np.isin(self.year, list(years)))[0]
        t = t[t >= self.window]
        loc, tt = np.meshgrid(np.arange(self.n_loc), t, indexing="ij")
        return torch.from_numpy(loc.ravel()).to(self.device), torch.from_numpy(tt.ravel()).to(self.device)

    def batch(self, loc, t):
        tt = t[:, None] + self.offs
        x = self.X[loc[:, None], tt]
        lc = self.logc[loc[:, None], tt].clone()
        lc[:, -1] = 0.0                                              # target month's cases are unknown
        return (x, lc, self.moy[tt], self.state[loc], loc), self.cases[loc, t]


def autocast(device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


@torch.no_grad()
def predict(model, panel, loc, t, bs=16384):
    model.eval()
    out_mu, out_p0, ys = [], [], []
    for i in range(0, len(loc), bs):
        inp, y = panel.batch(loc[i:i + bs], t[i:i + bs])
        with autocast(panel.device):
            lm, lp = model(*inp)
        out_mu.append(lm.float()); out_p0.append(lp.float()); ys.append(y)
    return torch.cat(out_mu), torch.cat(out_p0), torch.cat(ys)


def monthly_capture(expected, cases, t, budget=0.05):
    """Share of cases in the localities ranked top `budget` each month (as in predict_holdout.R, ties aside)."""
    got = 0.0
    for m in torch.unique(t):
        k = t == m
        e, c = expected[k], cases[k]
        n = math.ceil(budget * len(e))
        got += c[torch.topk(e, n).indices].sum().item()
    return got / max(cases.sum().item(), 1)


@torch.no_grad()
def evaluate(model, panel, loc, t):
    lm, lp, y = predict(model, panel, loc, t)
    nll = hurdle_nll(y, lm, lp, model.log_size.float()).item()
    exp = hurdle_mean(lm, lp, model.log_size.float())
    lag = panel.cases[loc, t - 1]
    return {"nll": nll, "capture5": monthly_capture(exp, y, t),
            "capture5_last_month": monthly_capture(lag + 1e-6 * torch.rand_like(lag), y, t),
            "predicted": exp.sum().item(), "observed": y.sum().item()}


def fit(panel, a, train_years, val_years=None, epochs=None, log=print):
    torch.manual_seed(a.seed)
    model = Forecaster(panel.n_feat, panel.n_loc, int(panel.state.max()) + 1, window=a.window, d=a.d,
                       heads=a.heads, layers=a.layers, loc_dim=a.loc_dim, dropout=a.dropout).to(panel.device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    loc, t = panel.pairs(train_years)
    steps = math.ceil(len(loc) / a.batch)
    if a.max_steps:
        steps = min(steps, a.max_steps)
    total = steps * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, total) / total))))
    vl = panel.pairs(val_years) if val_years else None
    log(f"  training targets: {len(loc):,} ({steps} steps per epoch)" + (f", validation: {len(vl[0]):,}" if vl else ""))
    hist, best, best_state, bad = [], float("inf"), None, 0
    for ep in range(1, (epochs or a.epochs) + 1):
        model.train()
        t0, run = time.time(), 0.0
        perm = torch.randperm(len(loc), device=panel.device)[: steps * a.batch]
        for s in range(steps):
            idx = perm[s * a.batch:(s + 1) * a.batch]
            inp, y = panel.batch(loc[idx], t[idx])
            with autocast(panel.device):
                lm, lp = model(*inp)
            loss = hurdle_nll(y, lm.float(), lp.float(), model.log_size)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            run += loss.item() if s % 50 == 0 else 0.0
        row = {"epoch": ep, "train_nll": run / max(1, math.ceil(steps / 50)), "size": model.log_size.exp().item(),
               "lr": sched.get_last_lr()[0], "seconds": round(time.time() - t0)}
        if vl:
            row.update({f"val_{k}": v for k, v in evaluate(model, panel, *vl).items()})
        hist.append(row)
        log("  " + "  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
        if vl:
            if row["val_nll"] < best - 1e-4:
                best, bad = row["val_nll"], 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= a.patience:
                    log(f"  early stop: no improvement for {a.patience} epochs")
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, pd.DataFrame(hist)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-end", type=int, default=None, help="default: the panel's train_end (its scaling years)")
    ap.add_argument("--val-year", type=int, default=None, help="default: train-end")
    ap.add_argument("--no-refit", action="store_true")
    ap.add_argument("--window", type=int, default=24)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--loc-dim", type=int, default=16)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--max-steps", type=int, default=0, help="cap steps per epoch (smoke tests)")
    ap.add_argument("--seed", type=int, default=324)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    device = pick_device(a.device)
    panel = Panel(Path(a.panel).expanduser(), a.window, device)
    a.train_end = a.train_end or panel.meta["train_end"]
    if a.train_end > panel.meta["train_end"]:
        raise SystemExit(f"The panel was scaled on years <= {panel.meta['train_end']}; rebuild it with --train-end {a.train_end}")
    a.val_year = a.val_year or a.train_end
    test_year = a.train_end + 1
    if test_year not in panel.year:
        raise SystemExit(f"No {test_year} in the panel")
    first = int(panel.year[a.window])
    out = Path(a.out).expanduser()
    (out / f"holdout_{test_year}").mkdir(parents=True, exist_ok=True)
    logf = open(out / "train.log", "a")

    def log(msg):
        print(msg, flush=True); logf.write(msg + "\n"); logf.flush()

    log(f"\n=== {time.strftime('%Y-%m-%d %H:%M')}  device={device}  panel={a.panel}  "
        f"{panel.n_loc} localities x {panel.n_t} months, {panel.n_feat} inputs")
    log(f"Stage 1: train {first}-{a.val_year - 1}, early stopping on {a.val_year}")
    model, hist = fit(panel, a, range(first, a.val_year), [a.val_year], log=log)
    best = hist.loc[hist.val_nll.idxmin()]
    best_epoch = int(best.epoch)
    log(f"Best epoch {best_epoch}: validation NLL {best.val_nll:.4f}, 5% monthly budget captures "
        f"{best.val_capture5:.1%} of {a.val_year} cases (last month's cases: {best.val_capture5_last_month:.1%})")
    hist["stage"] = 1
    if not a.no_refit:
        log(f"Stage 2: refit on {first}-{a.train_end} for {best_epoch} epochs")
        model, h2 = fit(panel, a, range(first, a.train_end + 1), epochs=best_epoch, log=log)
        hist = pd.concat([hist, h2.assign(stage=2)])
    hist.to_csv(out / "history.csv", index=False)

    # --- predict the test year ---
    loc, t = panel.pairs([test_year])
    lm, lp, y = predict(model, panel, loc, t)
    size = model.log_size.exp().item()
    with torch.no_grad():
        exp = hurdle_mean(lm, lp, model.log_size.float())
    test = evaluate(model, panel, loc, t)
    log(f"Test {test_year}: NLL {test['nll']:.4f}  observed {test['observed']:.0f}  predicted {test['predicted']:.0f}  "
        f"5% monthly budget captures {test['capture5']:.1%} (last month's cases: {test['capture5_last_month']:.1%})")
    states = dict(zip(panel.meta["uf_codes"], panel.meta["states"]))
    li, ti = loc.cpu().numpy(), t.cpu().numpy()
    p0 = torch.sigmoid(lp).cpu().numpy()
    pred = pd.DataFrame({"unique_id": panel.ids[li], "state_name": [states[u] for u in panel.uf[li]],
                         "year": panel.year[ti], "month": panel.month[ti], "cases": y.cpu().numpy().astype(int),
                         "cases_lag1": panel.cases[loc, t - 1].cpu().numpy().astype(int),
                         "expected": exp.cpu().numpy(), "eta": lm.cpu().numpy(), "p0": p0})
    pred.to_csv(out / f"holdout_{test_year}/All_predictions.csv.gz", index=False, float_format="%.6g")

    hp = pd.DataFrame({"term": ["size for nbinomial_0 zero-inflated observations",
                                "zero-probability parameter for zero-inflated nbinomial_0 (mean over rows; per-row in predictions)"],
                       "mean": [size, p0.mean()], "0.5quant": [size, np.median(p0)]})
    hp.to_csv(out / "All_locality_hyperpar.csv", index=False)
    emb = model.loc.weight.detach().cpu().numpy()
    pd.DataFrame(emb, columns=[f"e{i}" for i in range(emb.shape[1])]).assign(unique_id=panel.ids).to_csv(
        out / "locality_embedding.csv.gz", index=False, float_format="%.5g")
    torch.save({"state_dict": model.state_dict(), "args": vars(a), "meta": panel.meta}, out / "model.pt")
    (out / "run.json").write_text(json.dumps({"args": vars(a), "best_epoch": best_epoch, "test_year": test_year,
                                              "test": test, "size": size, "device": str(device)}, indent=1))
    log(f"Wrote {out}")


if __name__ == "__main__":
    main()
