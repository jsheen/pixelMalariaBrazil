"""Accuracy for the number of cases (log score: Table S2; weekly total: text only): typical (median) absolute error in the weekly total for the whole Amazon, with 95% intervals from
1,000 resamples of the municipalities; and the log score, from the page's bootstrap (app/data/weekly/compare_mining.js).
    python3 src/plots/paper/tables_counts.py      writes results/paper/table_counts.csv
"""
import json

import numpy as np
import pandas as pd

import forecast_performance as P
from common import OUT, ROOT

data, ids = P.weekly_2024(); Y = data[P.INLA]["cases"].to_numpy(float)
u, mun = np.unique([i.split("_")[0] for i in ids], return_inverse=True)
G = lambda a: np.stack([np.bincount(mun, a[:, j], len(u)) for j in range(a.shape[1])], 1)  # noqa: E731    # municipalities x weeks
g, W = G(Y), np.random.default_rng(324).multinomial(len(u), np.full(len(u), 1 / len(u)), 1000)
fit = json.loads((ROOT / "app/data/weekly/compare_mining.js").read_text().split("=", 1)[1].strip().rstrip(";"))["modes"]["hindsight"]["fit"]
rows = []
for name, k, key in (("Transformer", P.DL, "nll.Transformer (mining)"), ("INLA", P.INLA, "nll.INLA (case lags + mining)")):
    e = G(data[k]["expected"].to_numpy(float)); err = lambda w: 100 * np.median(np.abs(w @ e - w @ g) / (w @ g), axis=-1)  # noqa: E731
    b = np.percentile(err(W), [2.5, 97.5]); rows.append((name, err(np.ones(len(u))), *b, *(fit[key][v] for v in ("est", "lo", "hi"))))
d = pd.DataFrame(rows, columns=["model", "err", "err_lo", "err_hi", "log", "log_lo", "log_hi"]); d.to_csv(OUT / "table_counts.csv", index=False)
print(d.round(3).to_string()); print({k: v for k, v in fit.items() if "diff" in k})
