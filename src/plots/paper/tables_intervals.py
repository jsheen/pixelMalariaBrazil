"""95% intervals of Table 1's average precision and AUC (final case counts, all locality-weeks of 2024), and of the transformer's difference from each
other method: 1,000 resamples of the 190 municipalities, the same for every method.   python3 src/plots/paper/tables_intervals.py
Writes results/paper/table_accuracy_intervals.csv. Must reproduce tables.py and tables_last_year.py.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import figureS9 as S9
from common import OUT

NAMES = ["Transformer", "INLA", "Logistic baseline", "Last year's cases", "Last week's cases"]
REPS = 1000


def run(job):
    """(1 + REPS, 2): average precision and AUC, first with every municipality once; tied scores are one threshold, as in scikit-learn."""
    s, y, mun, W = job
    o = np.argsort(-s, kind="stable"); s, y, mun = s[o], y[o], mun[o]; cut = np.r_[0, np.flatnonzero(np.diff(s)) + 1]; out = np.empty((len(W), 2))
    for i, w in enumerate(W):
        v = w[mun]; p = np.add.reduceat(v * y, cut); a = np.add.reduceat(v, cut); q = a - p
        tp, al = p.cumsum(), a.cumsum(); P, N = tp[-1], al[-1] - tp[-1]
        out[i] = (p * tp / np.maximum(al, 1)).sum() / P, (q * (tp - p / 2)).sum() / (P * N)
    return out


if __name__ == "__main__":
    sets, nm, mun = S9.inputs(); Y, rules = sets["final counts"]
    W = np.vstack([np.ones(nm), np.random.default_rng(324).multinomial(nm, np.full(nm, 1 / nm), REPS)])
    y, m = (Y > 0).ravel().astype(float), np.repeat(mun, Y.shape[1])
    jobs = [(np.broadcast_to(np.asarray(rules[r], float).reshape(len(Y), -1), Y.shape).ravel(), y, m, W) for r in NAMES]
    with ProcessPoolExecutor(5) as ex:
        R = np.stack(list(ex.map(run, jobs)))
    T = pd.read_csv(OUT / "table_accuracy.csv").query("area == 'Brazilian Amazon' and set == 'all'").set_index("model"); L = pd.read_csv(OUT / "table_last_year.csv").set_index("set").loc["all"]
    rows = []
    for i, r in enumerate(NAMES):
        ref = L if r.startswith("Last year") else T.loc[r]; assert np.allclose(R[i, 0], [ref.ap, ref.auc], atol=2e-4), (r, R[i, 0], ref.ap, ref.auc)
        for j, k in enumerate(("ap", "auc")):
            rows.append((r, k, R[i, 0, j], *np.percentile(R[i, 1:, j], [2.5, 97.5])))
            if i:
                rows.append((f"Transformer - {r}", k, R[0, 0, j] - R[i, 0, j], *np.percentile(R[0, 1:, j] - R[i, 1:, j], [2.5, 97.5])))
    d = pd.DataFrame(rows, columns=["model", "measure", "estimate", "lo95", "hi95"]); d.to_csv(OUT / "table_accuracy_intervals.csv", index=False); print(d.round(4).to_string())
