"""Accuracy of ranking localities by their 2023 cases, for Tables 1 and S3 (same locality-weeks and outbreak definition as tables.py).
    python3 src/plots/paper/tables_last_year.py      writes results/paper/table_last_year.csv
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import figure3 as F
import forecast_performance as P
from common import OUT

data, ids = P.weekly_2024(); Y = data[P.INLA]["cases"].to_numpy(float)
m = pd.read_csv(F.SEC / "twokm_weekly/locality_case_weekly.csv", dtype={"unique_id": str}, usecols=["unique_id", "year", "week", "cases"])
m = m[m.year.between(2023, 2024) & m.unique_id.isin(ids)]
C = m.pivot_table(index="unique_id", columns=["year", "week"], values="cases", aggfunc="sum").reindex(ids).fillna(0).sort_index(axis=1).to_numpy()
n = C.shape[1]; assert np.array_equal(C[:, n - 52:], Y)
new = np.stack([(C[:, t - 4:t] == 0).all(1) for t in range(n - 52, n)], 1)
T = pd.read_csv(OUT / "table_accuracy.csv").query("area == 'Brazilian Amazon' and model == 'INLA'").set_index("set")
new[:, :4] = False                                                       # weeks 1-4 are left out, as in tables.py (its look-back uses 2024 only)
s = np.broadcast_to(np.asarray(F.rules["Last year's cases"], float).reshape(len(Y), -1), Y.shape); rows = []
for k, q in (("all", np.ones(Y.shape, bool)), ("new", new)):
    y = Y[q] > 0; assert (len(y), y.sum()) == (T.locality_weeks[k], T.with_cases[k]), (k, len(y), y.sum())
    rows.append((k, average_precision_score(y, s[q]), roc_auc_score(y, s[q])))
d = pd.DataFrame(rows, columns=["set", "ap", "auc"]); d.to_csv(OUT / "table_last_year.csv", index=False); print(d)
