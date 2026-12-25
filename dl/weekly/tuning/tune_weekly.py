"""One setting of the weekly transformer's random search, with one seed: train on 2006-2022, early stopping and score on 2023. 2024 is removed from the
data on loading, so it cannot take part.
    python dl/weekly/tuning/tune_weekly.py --panel PANEL.npz --config 0 --seed 324 [--out results/weekly/dl/tuning]
Uses dl/weekly/train_weekly.py and dl/train.py unchanged (the same as stage 1 of the model in use). Training targets start in 2006 for both
history lengths, so every setting learns from the same weeks. The panel's covariates are scaled on years up to 2023, as for the model in use.
Writes OUT/config_XX/seed_YYY/: history.csv, val_loss_by_locality.csv.gz (summed loss over 2023, no case counts), run.json (last, so a job that is
stopped and requeued starts again, and a finished one is skipped).
"""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import train_weekly as W                                  # noqa: E402  also sets dl/train.py's model to the weekly one
from model import hurdle_nll                              # noqa: E402

T = W.T
FIRST, VAL = 2006, 2023
FIXED = dict(heads=4, batch=4096, warmup=300, epochs=20, patience=3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True); ap.add_argument("--config", type=int, required=True); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", default="results/weekly/dl/tuning"); ap.add_argument("--device", default="auto")
    ap.add_argument("--max-steps", type=int, default=0, help="cap steps per epoch (smoke tests)"); ap.add_argument("--epochs", type=int, default=None)
    c = ap.parse_args()
    row = pd.read_json(HERE / "configs.json").set_index("config").loc[c.config]
    cfg = {k: (float(v) if k in ("lr", "weight_decay", "dropout") else int(v)) for k, v in row.items()}
    a = SimpleNamespace(**FIXED, **cfg, seed=c.seed, max_steps=c.max_steps); a.epochs = c.epochs or a.epochs
    out = Path(c.out).expanduser() / f"config_{c.config:02d}/seed_{c.seed}"
    if (out / "run.json").exists():
        print(f"{out} is done; skipped"); return
    out.mkdir(parents=True, exist_ok=True)

    dev = T.pick_device(c.device)
    p = W.WeeklyPanel(Path(c.panel).expanduser(), a.window, torch.device("cpu"))
    keep = p.year <= VAL; k = torch.from_numpy(np.flatnonzero(keep))
    p.year, p.week, p.n_t = p.year[keep], p.week[keep], int(keep.sum())
    p.X, p.cases, p.logc = (v[:, k].to(dev) for v in (p.X, p.cases, p.logc))
    p.moy, p.state, p.offs, p.device = p.moy[k].to(dev), p.state.to(dev), p.offs.to(dev), dev
    assert p.year.max() == VAL and p.X.shape[1] == p.cases.shape[1] == len(p.moy) == p.n_t
    assert p.year[104] == FIRST and p.week[104] == 1, "the longest history must reach the first training week"

    print(f"config {c.config}, seed {c.seed}: {cfg}  device={dev}  {p.n_loc} localities x {p.n_t} weeks, {p.year.min()}-{p.year.max()}", flush=True)
    t0 = time.time()
    model, hist = T.fit(p, a, range(FIRST, VAL), [VAL], log=lambda s: print(s, flush=True))
    hist.to_csv(out / "history.csv", index=False)
    loc, t = p.pairs([VAL]); lm, lp, y = T.predict(model, p, loc, t)
    with torch.no_grad():
        ll = hurdle_nll(y, lm, lp, model.log_size.float(), reduction="none").double().cpu().numpy()
    best = hist.loc[hist.val_nll.idxmin()]; assert abs(ll.mean() - best.val_nll) < 5e-4, (ll.mean(), best.val_nll)
    li = loc.cpu().numpy()
    pd.DataFrame({"unique_id": p.ids, "loss": np.bincount(li, ll, p.n_loc), "weeks": np.bincount(li, minlength=p.n_loc)}).to_csv(
        out / "val_loss_by_locality.csv.gz", index=False)
    r = {"config": c.config, "seed": c.seed, **cfg, "parameters": sum(v.numel() for v in model.parameters()), "best_epoch": int(best.epoch), "epochs_run": len(hist),
         "val_nll": float(ll.mean()), "val_capture5": float(best.val_capture5), "minutes": round((time.time() - t0) / 60, 1), "device": str(dev), "max_steps": c.max_steps}
    (out / "run.json").write_text(json.dumps(r, indent=1)); print(r)


if __name__ == "__main__":
    main()
