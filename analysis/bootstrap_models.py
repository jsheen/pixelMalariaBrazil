"""Paired bootstrap of the 2024 hold-out comparisons for the zinb2 and neighbour runs (hindsight, final inputs).

    python analysis/bootstrap_models.py [--reps 1000]      -> results/persistence/bootstrap_models.csv (summaries only)
Same method as dl/bootstrap_compare.py: resample municipalities with replacement (all of a municipality's localities
and periods together, since nearby localities are correlated); every model is scored on the same resample, so
differences are paired; each period the visit budget is the top X% of the resampled localities. Scores are each
model's 2024 predictions; ties broken by one fixed random order. Reports cases caught and wasted visits (visits to
localities with no case that period) at 1% and 5%, and paired differences with 95% intervals.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
MODELS = {
    "monthly": {"Last month's cases": None,
                "Transformer": "dl/train2023_mining",
                "Transformer + neighbours": "dl/train2023_mining_nb10",
                "INLA zinb0": "holdout_2km/train2023/caselags/mining",
                "INLA zinb2": "holdout_2km/train2023_zinb2/caselags/mining",
                "INLA zinb2 + neighbours": "holdout_2km/train2023_zinb2_nb10/caselags/mining"},
    "weekly": {"Last week's cases": None,
               "Transformer": "weekly/dl/train2023_mining",
               "Transformer + neighbours": "weekly/dl/train2023_mining_nb10_4wk",
               "INLA zinb0": "weekly/holdout_2km/train2023_fixrho",
               "INLA zinb2": "weekly/holdout_2km/train2023_fixrho_zinb2",
               "INLA zinb2 + neighbours": "weekly/holdout_2km/train2023_fixrho_zinb2_nb10_4wk"}}
PAIRS = [("Transformer + neighbours", "Transformer"), ("INLA zinb2", "INLA zinb0"),
         ("INLA zinb2 + neighbours", "INLA zinb2"), ("INLA zinb2 + neighbours", "INLA zinb0"),
         ("Transformer + neighbours", "INLA zinb2 + neighbours"), ("Transformer", "INLA zinb0")]
BUDGETS = (0.01, 0.05)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=324)
    a = ap.parse_args()
    out = []
    for level, models in MODELS.items():
        per = "week" if level == "weekly" else "month"
        base_name = list(models)[0]
        tr = R / models["Transformer"] / "holdout_2024/All_predictions.csv.gz"
        base = pd.read_csv(tr, usecols=["unique_id", per, "cases", "cases_lag1"], dtype={"unique_id": str})
        scores = {base_name: base.cases_lag1.astype(float).to_numpy()}
        for name, d in list(models.items())[1:]:
            x = base[["unique_id", per]].merge(pd.read_csv(R / d / "holdout_2024/All_predictions.csv.gz",
                                                           usecols=["unique_id", per, "expected"], dtype={"unique_id": str}),
                                               on=["unique_id", per], how="left")
            scores[name] = x.expected.fillna(-1).to_numpy()            # no prediction: ranked last
        mun = pd.factorize(base.unique_id.str.split("_").str[0])[0]
        p = pd.factorize(base[per])[0]
        cases = base.cases.to_numpy(float)
        rng = np.random.default_rng(a.seed)
        tie = rng.random(len(base))
        orders = {m: np.lexsort((tie, -s, p)) for m, s in scores.items()}   # by period, then score high to low
        n_mun = mun.max() + 1

        def score_all(wm):
            w = wm[mun]
            res = {}
            for m, o in orders.items():
                wo, po, co = w[o], p[o], cases[o]
                cw = np.cumsum(wo)
                start = np.r_[0, np.flatnonzero(np.diff(po)) + 1]
                cw = cw - np.repeat(np.r_[0, cw[start[1:] - 1]], np.diff(np.r_[start, len(po)]))
                tot_w = np.bincount(po, wo)
                tot_c = (w * cases).sum()
                for b in BUDGETS:
                    sel = (cw <= np.ceil(b * tot_w)[po]) & (wo > 0)
                    res[(m, b, "caught")] = (wo * co)[sel].sum() / tot_c
                    res[(m, b, "wasted")] = (wo[sel] * (co[sel] == 0)).sum() / wo[sel].sum()
            return res

        point = score_all(np.ones(n_mun))
        reps = []
        for r in range(a.reps):
            reps.append(score_all(rng.multinomial(n_mun, np.full(n_mun, 1 / n_mun)).astype(float)))
            if (r + 1) % 100 == 0:
                print(f"  {level}: {r + 1}/{a.reps}", end="\r", flush=True)
        print()
        for m in orders:
            for b in BUDGETS:
                for k in ("caught", "wasted"):
                    v = np.array([q[(m, b, k)] for q in reps])
                    out.append(dict(level=level, comparison=m, budget=b, measure=k, estimate=point[(m, b, k)],
                                    lo=np.quantile(v, .025), hi=np.quantile(v, .975)))
        for m1, m2 in PAIRS:
            for b in BUDGETS:
                for k in ("caught", "wasted"):
                    v = np.array([q[(m1, b, k)] - q[(m2, b, k)] for q in reps])
                    out.append(dict(level=level, comparison=f"{m1} minus {m2}", budget=b, measure=k,
                                    estimate=point[(m1, b, k)] - point[(m2, b, k)], lo=np.quantile(v, .025),
                                    hi=np.quantile(v, .975)))
    o = pd.DataFrame(out)
    o.to_csv(R / "persistence/bootstrap_models.csv", index=False, float_format="%.5g")
    d = o[o.comparison.str.contains(" minus ")].copy()
    for c in ("estimate", "lo", "hi"):
        d[c] = (100 * d[c]).round(1)
    d["interval"] = d.apply(lambda q: f"{q.estimate:+.1f} [{q.lo:+.1f}, {q.hi:+.1f}]", axis=1)
    print(d.pivot_table(index=["level", "comparison"], columns=["measure", "budget"], values="interval", aggfunc="first",
                        sort=False).to_string())


if __name__ == "__main__":
    main()
