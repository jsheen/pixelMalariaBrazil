"""The logistic baseline (own cases in the past 52 weeks, cases within 10 km in the past 4 weeks; fitted to 2023) as a way of choosing localities:
Figure 3's measures with the data available each Monday, and with final counts.   python3 src/plots/paper/logistic_targeting.py
Inputs known each Monday: the files made for the two models (~/pixelMalariaBrazil_secrets/realtime_weekly): the last 26 weeks as entered ("reported"),
or with the models' adjustment for late reports ("adjusted"); older weeks are final. Writes results/paper/logistic_targeting.csv (shares only).
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import figure3 as F
import figureS9 as S9
import forecast_performance as P
from common import *  # noqa: F401,F403

SEC, RT = F.SEC, F.SEC / "realtime_weekly"
BUDGETS, REPS, JOBS = np.array([1, 2, 5, 10, 20]) / 100, 1000, 5


def week_index(y, w):
    j4 = pd.Timestamp(int(y), 1, 4); start = j4 - pd.Timedelta(days=(j4.dayofweek + 1) % 7)
    return (start - pd.Timestamp(2000, 1, 2)).days // 7 + int(w) - 1


def scores():
    data, ids = P.weekly_2024(); ids = pd.Index(ids)
    m = pd.read_csv(SEC / "twokm_weekly/locality_case_weekly.csv", dtype={"unique_id": str}, usecols=["unique_id", "year", "week", "cases"])
    m = m[m.year.between(2021, 2024) & m.unique_id.isin(ids)]
    key = {k: week_index(*k) for k in {*zip(m.year, m.week)}}; t0, t1 = min(key.values()), max(key.values())
    C = np.zeros((len(ids), t1 - t0 + 1)); np.add.at(C, (ids.get_indexer(m.unique_id), np.array([key[k] for k in zip(m.year, m.week)]) - t0), m.cases.to_numpy(float))
    cs = np.c_[np.zeros(len(ids)), C.cumsum(1)]
    span = lambda t, a, b: cs[:, t - b + 1 - t0] - cs[:, t - a - t0]  # noqa: E731    # cases in weeks t-a .. t-b
    nb = pd.read_csv(SEC / "twokm_weekly/neighbour_features_10km_4wk.csv.gz", usecols=["unique_id", "year", "week", "nb10_log_lag1"], dtype={"unique_id": str})
    nb = nb[nb.year.between(2023, 2024) & nb.unique_id.isin(ids)]
    N = nb.pivot_table(index="unique_id", columns=["year", "week"], values="nb10_log_lag1").reindex(ids)
    X = {y: np.stack([np.stack([np.log1p(span(week_index(y, w), 52, 1)) for w in N[y].columns], 1), N[y].to_numpy()], -1) for y in (2023, 2024)}
    y23 = np.stack([C[:, week_index(2023, w) - t0] for w in N[2023].columns], 1) > 0
    ok = ~np.isnan(X[2023]).any(-1); lr = LogisticRegression().fit(X[2023][ok], y23[ok]); print("coefficients", lr.coef_[0].round(3))
    f = lambda x: lr.decision_function(np.nan_to_num(x).reshape(-1, 2)).reshape(x.shape[:2])  # noqa: E731
    out = {"final": f(X[2024])}
    weeks = list(N[2024].columns); T = [week_index(2024, w) for w in weeks]; assert len(T) == 52
    tok = pd.read_csv(RT / "transformer_cases_2024.csv.gz", dtype={"unique_id": str}, usecols=["unique_id", "t", "u", "cases_rep", "cases_nc"])
    tok = tok[tok.unique_id.isin(ids)]; assert (tok.t - tok.u).max() == 26 and (tok.t - tok.u).min() == 1 and set(tok.t) <= set(T)
    q = pd.read_csv(RT / "neighbour_features_realtime_2024_4wk_target.csv.gz", dtype={"unique_id": str}); q = q[q.unique_id.isin(ids)]
    old = np.stack([span(t, 52, 27) for t in T], 1)
    for name, k in (("reported", "rep"), ("adjusted", "nc")):
        own = np.zeros((len(ids), 52)); np.add.at(own, (ids.get_indexer(tok.unique_id), tok.t.to_numpy() - T[0]), tok[f"cases_{k}"].to_numpy(float))
        near = q.pivot(index="unique_id", columns="t", values=f"nb1_{k}").reindex(index=ids, columns=T).to_numpy(); print(name, f"neighbour inputs missing {np.isnan(near).mean():.2%}; own cases vs final {(own + old).sum() / np.expm1(X[2024][..., 0]).sum():.3f}")
        out[name] = f(np.stack([np.log1p(own + old), np.where(np.isnan(near), X[2024][..., 1], near)], -1))
    return ids, out


def start():
    global STATE
    S9.GRID = BUDGETS
    ids, s = scores(); sets, nm, mun = S9.inputs(); (Y, r), (Yf, rf) = sets["at the time"], sets["final counts"]
    use = {**{m: (Y, r[m]) for m in ("Transformer", "INLA", "Last year's cases", "Last week's cases")}, "Logistic, adjusted": (Y, s["adjusted"]), "Logistic, reported": (Y, s["reported"]),
           "Transformer, final": (Yf, rf["Transformer"]), "INLA, final": (Yf, rf["INLA"]), "Logistic, final": (Yf, s["final"])}
    ranked = []
    for y, z in use.values():
        o = np.lexsort((F.tie, -z), axis=0); ranked.append((o.T, np.take_along_axis(y, o, 0).T))
    S9.STATE = STATE = (ranked, nm, mun); return use, ids


if __name__ == "__main__":
    use, ids = start(); names = list(use); est = S9.shares(np.ones(F.n), STATE[0])
    with ProcessPoolExecutor(JOBS, initializer=start) as ex:
        B = np.concatenate(list(ex.map(S9.resample, np.array_split(324_000 + np.arange(REPS), JOBS * 2))))
    rows = []
    for v, lab in enumerate(("reached", "wasted")):
        for a, r in enumerate(names):
            rows += [(r, lab, b, est[a, v, j], *np.percentile(B[:, a, v, j], [2.5, 97.5])) for j, b in enumerate(BUDGETS)]
        for p, q in (("Transformer", "Logistic, adjusted"), ("INLA", "Logistic, adjusted"), ("Transformer", "Logistic, reported"), ("Transformer, final", "Logistic, final"), ("INLA, final", "Logistic, final")):
            a, c = names.index(p), names.index(q)
            rows += [(f"{p} - {q}", lab, b, est[a, v, j] - est[c, v, j], *np.percentile(B[:, a, v, j] - B[:, c, v, j], [2.5, 97.5])) for j, b in enumerate(BUDGETS)]
    d = pd.DataFrame(rows, columns=["rule", "measure", "budget", "estimate", "lo95", "hi95"]); d.to_csv(OUT / "logistic_targeting.csv", index=False, float_format="%.5g")
    print(d[d.budget.isin([0.01, 0.05, 0.1])].round(1).to_string(index=False))
    for r, (o, y) in zip(names, STATE[0]):
        c = 100 * y.T.cumsum(0).sum(1) / y.sum(); print(r, "localities a week for 50/75/90% of cases", [int(np.argmax(c >= g)) + 1 for g in (50, 75, 90)])
    uf = np.array([i[:2] for i in ids])
    for u, nme in (("12", "Acre"), ("16", "Amapá"), ("13", "Amazonas"), ("51", "Mato Grosso"), ("15", "Pará"), ("11", "Rondônia"), ("14", "Roraima")):
        m = np.flatnonzero(uf == u); k = int(np.ceil(0.05 * len(m))); res = {}
        for r in ("Transformer", "INLA", "Logistic, adjusted", "Last year's cases"):
            y, z = use[r]; o = np.lexsort((F.tie[m], -z[m]), axis=0)[:k]; res[r] = round(100 * np.take_along_axis(y[m], o, 0).sum() / y[m].sum(), 1)
        print(nme, res)
