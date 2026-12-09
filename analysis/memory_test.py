"""Does case history older than two years help predict a locality's cases, beyond what the models already see?
The transformer reads 24 months, INLA last month and the 12-month mean; both also learn one fixed level per locality.

    python analysis/memory_test.py      -> results/persistence/memory_regression.csv, memory_onsets.csv
1. Two-way fixed-effects regression (locality + state x month effects, as analysis/spread_tests.py), 2006-2024:
   log1p(cases_t) on own log1p(cases) at lags 1, 2, 3, 12, the mean of log1p over months 1-12 and 13-24 back
   (inside the models' window) and over months 25-36 back (outside it). The locality effects play the models'
   fixed level, so the 25-36 term measures what older history adds on top of both.
2. Localities with no cases for 3 months: chance of cases this month by months since their last case (> 24 = the
   last case is outside the models' window).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cases_matrix import load  # noqa: E402
from spread_tests import OUT, demean  # noqa: E402


def window_mean(L, a, b):
    """Mean of L over months t-b .. t-a, for every t (NaN where not available)."""
    cs = np.concatenate([np.zeros((L.shape[0], 1)), np.cumsum(L, 1)], 1)
    out = np.full(L.shape, np.nan)
    t = np.arange(b, L.shape[1])
    out[:, t] = (cs[:, t - a + 1] - cs[:, t - b]) / (b - a + 1)
    return out


def main():
    d = load()
    C = d["C"]
    L = np.log1p(C.astype(float))
    n, T = L.shape
    t = np.arange(36, T)
    cols = {"own_lag1": L[:, t - 1], "own_lag2": L[:, t - 2], "own_lag3": L[:, t - 3], "own_lag12": L[:, t - 12],
            "mean_months_1_12": window_mean(L, 1, 12)[:, t], "mean_months_13_24": window_mean(L, 13, 24)[:, t],
            "mean_months_25_36 (outside window)": window_mean(L, 25, 36)[:, t]}
    names = list(cols)
    X = np.column_stack([cols[k].ravel() for k in names] + [L[:, t].ravel()])
    loc = np.repeat(np.arange(n), len(t)); tt = np.tile(t, n)
    st = pd.factorize(d["state"])[0][loc]
    stm = pd.factorize(pd.Series(st).astype(str) + "_" + pd.Series(tt).astype(str))[0]
    Z = demean(X, [loc, stm])
    Xd, y = Z[:, :-1], Z[:, -1]
    inv = np.linalg.inv(Xd.T @ Xd)
    b = inv @ Xd.T @ y
    e = y - Xd @ b
    G = np.column_stack([np.bincount(loc, Xd[:, c] * e) for c in range(Xd.shape[1])])
    se = np.sqrt(np.diag(inv @ (G.T @ G) @ inv))
    r2 = lambda m: 1 - ((y - Xd[:, m] @ np.linalg.lstsq(Xd[:, m], y, rcond=None)[0]) ** 2).sum() / (y ** 2).sum()  # noqa: E731
    full, no_old = r2(slice(None)), r2(slice(0, len(names) - 1))
    reg = pd.DataFrame({"term": names, "coef": b, "se": se, "coef_per_sd": b * X[:, :-1].std(0)})
    reg.to_csv(OUT / "memory_regression.csv", index=False, float_format="%.5g")
    print(f"Regression on {len(y):,} locality-months:\n", reg.round(4).to_string(index=False))
    print(f"Within R2: {no_old:.4f} without months 25-36, {full:.4f} with")
    pd.DataFrame({"model": ["without months 25-36", "with"], "within_r2": [no_old, full]}).to_csv(
        OUT / "memory_r2.csv", index=False, float_format="%.6g")

    t = np.arange(3, T)
    risk = (C[:, t - 1] == 0) & (C[:, t - 2] == 0) & (C[:, t - 3] == 0)
    has = C > 0
    last = np.full(C.shape, -10 ** 6)                     # month of the most recent case before t
    run = np.full(n, -10 ** 6)
    for j in range(T):
        last[:, j] = run
        run = np.where(has[:, j], j, run)
    since = (t[None, :] - last[:, t])[risk]
    onset = C[:, t][risk] > 0
    lab = pd.cut(since, [3.5, 6.5, 12.5, 24.5, 36.5, 60.5, 10 ** 7],
                 labels=["4-6", "7-12", "13-24", "25-36", "37-60", "over 60 (or none)"])
    tab = pd.DataFrame({"months_since_last_case": lab, "onset": onset}).groupby("months_since_last_case", observed=True) \
        .onset.agg(chance_of_cases_this_month="mean", locality_months_at_risk="size").reset_index()
    tab.to_csv(OUT / "memory_onsets.csv", index=False, float_format="%.5g")
    print(tab.to_string(index=False))


def figure(reg, tab, r2=None):
    """Page for analysis/spread_report.py: what older case history adds (regression) and onsets by time since a case."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(14, 7.5), layout="constrained")
    r = reg.iloc[::-1]
    col = ["#f47230" if "outside" in t else "#257de0" if "mean" in t else "#999" for t in r.term]
    ax[0].barh(r.term, r.coef, xerr=1.96 * r.se, color=col)
    ax[0].set_xlabel("coefficient on log(1 + cases) this month (95% CI)")
    ax[0].set_title("Own history: what each part adds, with locality and state x month effects", loc="left", fontsize=10)
    x = np.arange(len(tab))
    ax[1].bar(x, tab.chance_of_cases_this_month, color=["#257de0"] * 3 + ["#f47230"] * (len(tab) - 3))
    ax[1].set_xticks(x, tab.months_since_last_case, rotation=15)
    for i, q in tab.iterrows():
        ax[1].text(i, q.chance_of_cases_this_month, f"{q.chance_of_cases_this_month:.1%}", ha="center", va="bottom", fontsize=9)
    ax[1].set_ylim(0, tab.chance_of_cases_this_month.max() * 1.15)
    ax[1].set_xlabel("months since the locality's last case (orange: outside the models' 24-month window)")
    ax[1].set_title("Locality with no cases for 3 months: chance of cases this month", loc="left", fontsize=10)
    for a in ax:
        a.grid(alpha=.25)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.suptitle("Does case history older than two years matter?", x=0.02, ha="left", fontsize=13, weight="bold")
    note = ("The transformer reads 24 months (104 weeks), INLA last month and the 12-month mean; both also learn one fixed level "
            "per locality.\nLeft: with locality effects standing in for that level, months 25-36 back add almost nothing"
            + (f" (within R\u00b2 {r2[0]:.4f} -> {r2[1]:.4f})" if r2 else "") + ", and months 13-24 nothing beyond the last 12.\n"
            "Right: time since the last case predicts flare-ups strongly on its own, but long-quiet localities are the low-level "
            "ones the fixed locality level already captures.\nConclusion: no gain expected from adding older history.")
    fig.supxlabel(note, fontsize=8.5, color="#555", x=0.02, ha="left")
    return fig


if __name__ == "__main__":
    main()
