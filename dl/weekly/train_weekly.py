"""Train the weekly transformer forecaster as a hold-out and predict the test epi year (weekly copy of dl/train.py).

    python dl/weekly/train_weekly.py --panel ~/pixelMalariaBrazil_secrets/dl/panel_weekly_train2023_mining.npz \
                                     --out results/weekly/dl/train2023_mining

Reuses dl/train.py (two stages: early stopping on TRAIN_END, refit on <= TRAIN_END, predict TRAIN_END + 1) and
dl/model.py unchanged, with week for month:
  - one token per epi week; the calendar embedding has 53 entries (epi week of the year) instead of 12 months
  - --window defaults to 104 weeks, the same two years of history as the monthly model's 24 months
  - the 5% budget in the log is per week (top 5% of localities each week)
Outputs in OUT/ as dl/train.py's, with `week` in place of `month`:
  holdout_<year>/All_predictions.csv.gz   unique_id, state_name, year, week, cases, cases_lag1, expected, eta, p0
  All_locality_hyperpar.csv, locality_embedding.csv.gz, model.pt, history.csv, run.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import train as T                                     # noqa: E402  dl/train.py
from model import Forecaster, hurdle_mean            # noqa: E402  dl/model.py


class WeeklyForecaster(Forecaster):
    """dl/model.py's Forecaster with a 53-entry week-of-year embedding in place of the 12 months."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.moy = nn.Embedding(53, self.moy.embedding_dim)


class WeeklyPanel(T.Panel):
    """dl/train.py's Panel read from a weekly panel: the calendar index is the epi week (0-52)."""

    def __init__(self, path, window, device):
        z = np.load(path)
        self.meta = json.loads(Path(path).with_suffix(".json").read_text())
        self.ids, self.year, self.week = z["ids"], z["year"], z["week"]
        self.X = torch.from_numpy(z["X"]).to(device)
        self.cases = torch.from_numpy(z["cases"]).to(device)
        self.logc = torch.log1p(self.cases)
        self.state = torch.from_numpy(z["state_idx"]).long().to(device)
        self.moy = torch.from_numpy(z["week"] - 1).long().to(device)
        self.uf = z["uf"]
        self.window, self.device = window, device
        self.offs = torch.arange(-window, 1, device=device)
        self.n_loc, self.n_t, self.n_feat = self.X.shape


T.Forecaster = WeeklyForecaster                      # T.fit builds the model from this name


def main():
    a = parse()
    device = T.pick_device(a.device)
    panel = WeeklyPanel(Path(a.panel).expanduser(), a.window, device)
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
        f"{panel.n_loc} localities x {panel.n_t} weeks, {panel.n_feat} inputs, window {a.window} weeks")
    log(f"Stage 1: train {first}-{a.val_year - 1}, early stopping on {a.val_year}")
    model, hist = T.fit(panel, a, range(first, a.val_year), [a.val_year], log=log)
    best = hist.loc[hist.val_nll.idxmin()]
    best_epoch = int(best.epoch)
    log(f"Best epoch {best_epoch}: validation NLL {best.val_nll:.4f}, 5% weekly budget captures "
        f"{best.val_capture5:.1%} of {a.val_year} cases (last week's cases: {best.val_capture5_last_month:.1%})")
    hist["stage"] = 1
    if not a.no_refit:
        log(f"Stage 2: refit on {first}-{a.train_end} for {best_epoch} epochs")
        model, h2 = T.fit(panel, a, range(first, a.train_end + 1), epochs=best_epoch, log=log)
        hist = pd.concat([hist, h2.assign(stage=2)])
    hist.to_csv(out / "history.csv", index=False)

    loc, t = panel.pairs([test_year])
    lm, lp, y = T.predict(model, panel, loc, t)
    size = model.log_size.exp().item()
    with torch.no_grad():
        exp = hurdle_mean(lm, lp, model.log_size.float())
    test = T.evaluate(model, panel, loc, t)
    log(f"Test {test_year}: NLL {test['nll']:.4f}  observed {test['observed']:.0f}  predicted {test['predicted']:.0f}  "
        f"5% weekly budget captures {test['capture5']:.1%} (last week's cases: {test['capture5_last_month']:.1%})")
    states = dict(zip(panel.meta["uf_codes"], panel.meta["states"]))
    li, ti = loc.cpu().numpy(), t.cpu().numpy()
    p0 = torch.sigmoid(lp).cpu().numpy()
    pred = pd.DataFrame({"unique_id": panel.ids[li], "state_name": [states[u] for u in panel.uf[li]],
                         "year": panel.year[ti], "week": panel.week[ti], "cases": y.cpu().numpy().astype(int),
                         "cases_lag1": panel.cases[loc, t - 1].cpu().numpy().astype(int),
                         "expected": exp.cpu().numpy(), "eta": lm.cpu().numpy(), "p0": p0})
    pred.to_csv(out / f"holdout_{test_year}/All_predictions.csv.gz", index=False, float_format="%.6g")

    pd.DataFrame({"term": ["size for nbinomial_0 zero-inflated observations",
                           "zero-probability parameter for zero-inflated nbinomial_0 (mean over rows; per-row in predictions)"],
                  "mean": [size, p0.mean()], "0.5quant": [size, np.median(p0)]}).to_csv(out / "All_locality_hyperpar.csv", index=False)
    emb = model.loc.weight.detach().cpu().numpy()
    pd.DataFrame(emb, columns=[f"e{i}" for i in range(emb.shape[1])]).assign(unique_id=panel.ids).to_csv(
        out / "locality_embedding.csv.gz", index=False, float_format="%.5g")
    torch.save({"state_dict": model.state_dict(), "args": vars(a), "meta": panel.meta}, out / "model.pt")
    (out / "run.json").write_text(json.dumps({"args": vars(a), "best_epoch": best_epoch, "test_year": test_year,
                                              "test": test, "size": size, "device": str(device), "unit": "epi week"}, indent=1))
    log(f"Wrote {out}")


def parse():
    """dl/train.py's options (same defaults, except --window 104)."""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-end", type=int, default=None)
    ap.add_argument("--val-year", type=int, default=None)
    ap.add_argument("--no-refit", action="store_true")
    ap.add_argument("--window", type=int, default=104)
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
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=324)
    ap.add_argument("--device", default="auto")
    return ap.parse_args()


if __name__ == "__main__":
    main()
