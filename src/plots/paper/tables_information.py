"""How good the forecast probabilities are that a locality has any case in a week of 2024 (final case counts as inputs), for the three methods that give one.
    python3 src/plots/paper/tables_information.py
Uncertainty removed: 1 - (mean log loss) / (mean log loss of the 2023 average rate for every locality-week), i.e. the share of the entropy explained.
Writes results/paper/table_information.csv (Table 1; 95% intervals from 1,000 resamples of the municipalities) and calibration.csv (Figure S10G, H).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import forecast_performance as P
import logistic_targeting as L
from pathlib import Path

from common import OUT

if __name__ == "__main__":
    data, ids = P.weekly_2024(); cases = data[P.INLA]["cases"]; new = P.W.new_outbreak_mask(cases); weeks = list(cases.columns); sid = [str(i) for i in ids]
    read = lambda m, c: pd.read_csv(P.SRC[m], usecols=["unique_id", "week", *c], dtype={"unique_id": str})  # noqa: E731
    wide = lambda t, c: t.pivot(index="unique_id", columns="week", values=c).reindex(index=sid).sort_index(axis=1).to_numpy(float)  # noqa: E731
    dl = read(P.DL, ["cases", "p0"]); Y = wide(dl, "cases") > 0; assert (Y == (cases.to_numpy() > 0)).all()
    h = pd.read_csv(Path(P.SRC[P.INLA]).parents[1] / "All_locality_hyperpar.csv"); hp = lambda k: float(h.loc[h.term.str.contains(k), "0.5quant"].iloc[0])  # noqa: E731
    s, a, mu = hp("^size"), hp("alpha"), np.exp(wide(read(P.INLA, ["eta"]), "eta")); z = 1 - (mu / (1 + mu)) ** a       # as dl/neighbours/zinb2_patch.py
    lid, score = L.scores(); assert [str(i) for i in lid] == sid
    pr = {"Transformer": 1 - wide(dl, "p0"), "INLA": 1 - (z + (1 - z) * (s / (s + mu)) ** s), "Logistic baseline": 1 / (1 + np.exp(-score["final"]))}
    b = P.W.baseline(ids)["new"]["logistic baseline"].reindex(columns=weeks).to_numpy(); prn = {**pr, "Logistic baseline": 1 / (1 + np.exp(-b))}     # new outbreaks: the baseline fitted to such weeks
    acc = pd.read_csv(OUT / "table_accuracy.csv").query("area == 'Brazilian Amazon'").set_index(["set", "model"]).auc
    for m, q in pr.items():
        assert not np.isnan(q).any(); [print(m, w, round(roc_auc_score(Y[k], v[k]), 4)) or np.testing.assert_allclose(roc_auc_score(Y[k], v[k]), acc[w, m], atol=2e-4) for w, k, v in (("all", np.ones_like(Y), q), ("new", new, prn[m]))]
    c = pd.read_csv(L.SEC / "twokm_weekly/locality_case_weekly.csv", dtype={"unique_id": str}, usecols=["unique_id", "year", "week", "cases"])
    c = c[(c.year == 2023) & (c.cases > 0) & c.unique_id.isin(sid)]; base = len(c.drop_duplicates(["unique_id", "week"])) / 52 / len(sid)
    u, mun = np.unique([i.split("_")[0] for i in sid], return_inverse=True); W = np.random.default_rng(324).multinomial(len(u), np.full(len(u), 1 / len(u)), 1000)
    G = lambda x: np.bincount(mun, x.sum(1), len(u))  # noqa: E731
    loss = lambda q: -np.log2(np.clip(np.where(Y, q, 1 - q), 1e-12, 1))  # noqa: E731
    ref = G(loss(np.full(Y.shape, base))); B = {m: G(loss(q)) for m, q in pr.items()}
    row = lambda n, num: (n, 100 * num.sum() / ref.sum(), *np.percentile(100 * (W @ num) / (W @ ref), [2.5, 97.5]))  # noqa: E731
    d = pd.DataFrame([row(m, ref - b) for m, b in B.items()] + [row(f"Transformer - {m}", B[m] - B["Transformer"]) for m in list(B)[1:]], columns=["model", "estimate", "lo95", "hi95"])
    d.to_csv(OUT / "table_information.csv", index=False); print(f"2023 rate {base:.4f}, uncertainty {ref.sum() / Y.size:.4f} bits per locality-week\n", d.round(2).to_string())
    rows = []
    for which, k, e, qs in (("all", np.ones_like(Y), np.linspace(0, 1, 11), pr), ("new", new, np.r_[np.arange(0, 0.31, 0.05), 0.4, 0.5], prn)):
        for m, q in qs.items():
            for lo, hi in zip(e, e[1:]):
                i = k & (q >= lo) & (q < hi if hi < 1 else q <= 1); n, y = G(i * 1.0), G((i & Y) * 1.0)
                if n.sum() >= 200:
                    b = (W @ y) / np.maximum(W @ n, 1); rows.append((which, m, lo, hi, int(n.sum()), q[i].mean(), Y[i].mean(), *np.percentile(b, [2.5, 97.5])))
    r = pd.DataFrame(rows, columns=["set", "model", "lo", "hi", "n", "predicted", "observed", "obs_lo", "obs_hi"]); r.to_csv(OUT / "calibration.csv", index=False); print(r.round(3).to_string())
