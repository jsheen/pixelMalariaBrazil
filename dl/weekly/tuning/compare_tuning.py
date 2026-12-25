"""Compare the settings of the random search on 2023 and apply the rules fixed before it ran.
    python dl/weekly/tuning/compare_tuning.py [--out results/weekly/dl/tuning]
Each setting's loss is the mean over its 3 seeds.
Rules: 1. switch only if the setting with the lowest 2023 loss beats the current one (config 0) with a 95% interval, from 1,000 resamples of the
municipalities, below zero, and also has the lower loss with each of the 3 seeds. 2. Run 20 more settings if it does, or if the best three all sit
at the same edge of a range. After a switch, the model is refitted once on data to 2023 with seed 324, as now, and tested once on 2024.
The interval does not allow for the best of 20 having been picked on the same year, so it favours switching a little.
Writes OUT/tuning_table.csv (settings) and tuning_runs.csv (all runs) (no case counts).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from make_configs import CURRENT, LOG, N, PICK, SEEDS

ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results/weekly/dl/tuning"); out = Path(ap.parse_args().out).expanduser()
runs = pd.DataFrame([json.loads(f.read_text()) for f in sorted(out.glob("config_*/seed_*/run.json"))]).set_index(["config", "seed"]).sort_index()
missing = [(c, q) for c in range(N) for q in SEEDS if (c, q) not in runs.index]
if missing:
    raise SystemExit(f"{len(missing)} of {N * len(SEEDS)} runs not finished: {missing}. No comparison until all are in.")
if runs.max_steps.any():
    raise SystemExit("Smoke-test runs present")
runs.to_csv(out / "tuning_runs.csv")
V = runs.val_nll.unstack("seed")
d = runs.groupby("config")[[*CURRENT, "parameters"]].first().join(runs.groupby("config")[["best_epoch", "epochs_run", "val_nll", "val_capture5", "minutes"]].mean())
d["seed_sd"], d["seeds_better"] = V.std(axis=1), V.lt(V.loc[0], axis=1).sum(axis=1)
assert all(np.isclose(d.loc[0, k], v) for k, v in CURRENT.items()), "config 0 is not the current model"


def losses(c):
    x = [pd.read_csv(out / f"config_{c:02d}/seed_{q}/val_loss_by_locality.csv.gz", dtype={"unique_id": str}).set_index("unique_id") for q in SEEDS]
    assert all(y.index.equals(x[0].index) and (y.weeks == x[0].weeks).all() for y in x)
    return x[0].assign(loss=sum(y.loss for y in x) / len(x))


L = [losses(c) for c in d.index]
assert all(x.index.equals(L[0].index) and (x.weeks == L[0].weeks).all() for x in L)
g = L[0].index.str.split("_").str[0]
S = np.stack([x.loss.groupby(g).sum().to_numpy() for x in L]); n = L[0].weeks.groupby(g).sum().to_numpy()       # settings x municipalities
w = np.random.default_rng(324).multinomial(len(n), np.full(len(n), 1 / len(n)), 1000)
B = (w @ (S - S[0]).T) / (w @ n)[:, None]
d["difference"] = (S.sum(1) - S[0].sum()) / n.sum(); d["lo95"], d["hi95"] = np.percentile(B, [2.5, 97.5], axis=0)
d = d.sort_values("val_nll"); d.to_csv(out / "tuning_table.csv")
print(d.round(5).to_string())

best = d.index[0]; switch = best != 0 and d.hi95.iloc[0] < 0 and d.seeds_better.iloc[0] == len(SEEDS); top = d.head(3); edge = []
for k, (a, b) in LOG.items():
    u = (np.log(top[k]) - np.log(a)) / (np.log(b) - np.log(a)); edge += [f"{k} low"] * bool((u < 0.1).all()) + [f"{k} high"] * bool((u > 0.9).all())
for k, v in PICK.items():
    if k != "window":                                                          # only two values
        edge += [f"{k} = {e}" for e in (v[0], v[-1]) if (top[k] == e).all()]
print(f"\nBest: config {best}, loss {d.val_nll.iloc[0]:.5f} against {d.val_nll[0]:.5f} now; difference {d.difference.iloc[0]:.5f} ({d.lo95.iloc[0]:.5f} to {d.hi95.iloc[0]:.5f}), better with {d.seeds_better.iloc[0]} of {len(SEEDS)} seeds")
print("Switch:", "YES, clearly better on 2023" if switch else "NO, keep the current settings")
print("20 more settings:", "YES: " + "; ".join((["a clear winner"] if switch else []) + edge) if switch or edge else "NO")
