"""Is there local spread or travelling waves of malaria between localities? Two checks on the raw monthly cases.

    python analysis/spread_tests.py     -> results/persistence/{spread_regression.csv, onset_by_neighbours.csv,
                                                                 knox.csv, spread_tests.pdf}
1. Local spread. Two-way fixed-effects regression, one row per locality-month (2004-2024):
     log1p(cases_t) ~ own log1p(cases) at lags 1, 2, 3, 12
                    + mean log1p(cases) of the locality's 6 nearest neighbours (symmetric, as the model's graph) at lags 1, 2
                    + mean log1p(cases) of the localities 30-60 km away (a placebo ring) at lag 1
                    + locality effects + state x month effects (each state's own seasonality and trend).
   Spread shows as neighbours' past cases mattering beyond the locality's own past and its state's month, and more
   than the far ring's. Standard errors clustered by locality. Plus the plain table: chance a locality with no cases in
   the last 3 months has cases this month, by its neighbours' cases last month.
2. Space-time clustering (Knox). Events: outbreak onsets, a locality-month with cases after 3 months with none.
   Pairs of onsets at different localities are counted by distance band and by lag (months between them, 0-6), and
   compared with the same counts after shuffling the onset months among a state's onsets (or a municipality's):
   which keeps where onsets happen and the state's timing, and breaks only their space-time link. Ratio > 1: onsets
   near in space are also near in time. A wave shows as the excess moving to larger distances at longer lags.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cases_matrix import ROOT, load  # noqa: E402

OUT = ROOT / "results/persistence"
BANDS = [0, 5, 10, 20, 40, 80, 160]          # km
LAGS = range(0, 7)                           # months
N_PERM = 19


def xy_km(lat, lon):
    lat0 = np.deg2rad(np.mean(lat))
    return np.c_[np.deg2rad(lon) * 6371 * np.cos(lat0), np.deg2rad(lat) * 6371]


def knn_graph(xy, k=6):
    _, j = cKDTree(xy).query(xy, k + 1)
    n = len(xy)
    A = sparse.csr_matrix((np.ones(n * k), (np.repeat(np.arange(n), k), j[:, 1:].ravel())), (n, n))
    A = ((A + A.T) > 0).astype(float)
    return sparse.diags(1 / np.asarray(A.sum(1)).ravel()) @ A          # row-normalised: neighbour mean


def ring_graph(xy, lo=30, hi=60):
    D = cKDTree(xy).sparse_distance_matrix(cKDTree(xy), hi, output_type="coo_matrix")
    keep = D.data > lo
    A = sparse.csr_matrix((np.ones(keep.sum()), (D.row[keep], D.col[keep])), D.shape)
    deg = np.asarray(A.sum(1)).ravel()
    return sparse.diags(np.where(deg > 0, 1 / np.maximum(deg, 1), 0)) @ A, deg > 0


def demean(X, groups, iters=8):
    """Remove two sets of fixed effects by alternating projections (columns of X, groups = list of int codes)."""
    X = X.copy()
    for _ in range(iters):
        for g in groups:
            cnt = np.bincount(g)
            for c in range(X.shape[1]):
                X[:, c] -= (np.bincount(g, X[:, c]) / cnt)[g]
    return X


def regression(d, xy):
    L = np.log1p(d["C"].astype(float))
    n, T = L.shape
    nb = knn_graph(xy) @ L
    rg, has_ring = ring_graph(xy)
    ring = rg @ L
    t0 = 12
    t = np.arange(t0, T)
    loc = np.repeat(np.arange(n), len(t))
    tt = np.tile(t, n)
    cols = {"own_lag1": L[:, t - 1], "own_lag2": L[:, t - 2], "own_lag3": L[:, t - 3], "own_lag12": L[:, t - 12],
            "neighbours_lag1": nb[:, t - 1], "neighbours_lag2": nb[:, t - 2], "ring_30_60km_lag1": ring[:, t - 1]}
    names = list(cols)
    X = np.column_stack([cols[k].ravel() for k in names] + [L[:, t].ravel()])
    ok = np.repeat(has_ring, len(t))
    X, loc, tt = X[ok], loc[ok], tt[ok]
    st = pd.factorize(d["state"])[0][loc]
    stm = pd.factorize(pd.Series(st).astype(str) + "_" + pd.Series(tt).astype(str))[0]
    Z = demean(X, [loc, stm])
    Xd, y = Z[:, :-1], Z[:, -1]
    XtX_inv = np.linalg.inv(Xd.T @ Xd)
    b = XtX_inv @ Xd.T @ y
    e = y - Xd @ b
    S = np.zeros((Xd.shape[1], Xd.shape[1]))
    G = np.column_stack([np.bincount(loc, Xd[:, c] * e) for c in range(Xd.shape[1])])   # clustered by locality
    S = G.T @ G
    se = np.sqrt(np.diag(XtX_inv @ S @ XtX_inv))
    sd = X[:, :-1].std(0)
    r = pd.DataFrame({"term": names, "coef": b, "se": se, "coef_per_sd": b * sd})
    r["note"] = "log1p(cases) on log1p(cases); locality and state x month effects; SE clustered by locality"
    return r, int(ok.sum())


def onset_table(d, xy):
    C = d["C"]
    n, T = C.shape
    A = knn_graph(xy) > 0
    nbsum = A.astype(float) @ C.astype(float)
    t = np.arange(3, T)
    risk = (C[:, t - 1] == 0) & (C[:, t - 2] == 0) & (C[:, t - 3] == 0)
    nb_last = nbsum[:, t - 1][risk]
    onset = C[:, t][risk] > 0
    bins = pd.cut(nb_last, [-0.5, 0.5, 4.5, 19.5, np.inf], labels=["0", "1-4", "5-19", "20+"])
    tab = pd.DataFrame({"neighbour_cases_last_month": bins, "onset": onset}).groupby(
        "neighbour_cases_last_month", observed=True).onset.agg(["mean", "size"]).reset_index()
    return tab.rename(columns={"mean": "chance_of_cases_this_month", "size": "locality_months_at_risk"})


def knox(d, xy, strata_key):
    C = d["C"]
    n, T = C.shape
    t = np.arange(3, T)
    on = (C[:, t] > 0) & (C[:, t - 1] == 0) & (C[:, t - 2] == 0) & (C[:, t - 3] == 0)
    li, ti = np.nonzero(on)
    ti = ti + 3
    D = cKDTree(xy).sparse_distance_matrix(cKDTree(xy), BANDS[-1], output_type="coo_matrix")
    off = D.row != D.col
    D = sparse.coo_matrix((D.data[off], (D.row[off], D.col[off])), D.shape)
    A = []
    for lo, hi in zip(BANDS[:-1], BANDS[1:]):
        k = (D.data > lo) & (D.data <= hi)
        A.append(sparse.csr_matrix((np.ones(k.sum()), (D.row[k], D.col[k])), D.shape))

    def counts(tv):
        E = sparse.csr_matrix((np.ones(len(li)), (li, tv)), (n, T)).toarray()
        out = np.zeros((len(A), len(LAGS)))
        for b, Ab in enumerate(A):
            AE = Ab @ E
            for j, lag in enumerate(LAGS):
                out[b, j] = (E[:, :T - lag] * AE[:, lag:]).sum() if lag else (E * AE).sum() / 2
        return out

    obs = counts(ti)
    strata = pd.factorize(d[strata_key][li])[0]
    rng = np.random.default_rng(1)
    perm = []
    for p in range(N_PERM):
        tv = ti.copy()
        for s in np.unique(strata):
            k = np.flatnonzero(strata == s)
            tv[k] = rng.permutation(tv[k])
        perm.append(counts(tv))
        print(f"  {strata_key} permutation {p + 1}/{N_PERM}", end="\r", flush=True)
    perm = np.array(perm)
    rows = []
    for b, (lo, hi) in enumerate(zip(BANDS[:-1], BANDS[1:])):
        for j, lag in enumerate(LAGS):
            e = perm[:, b, j].mean()
            rows.append(dict(null=f"shuffle within {strata_key}", band_km=f"{lo}-{hi}", lag_months=lag, observed=obs[b, j],
                             expected=e, ratio=obs[b, j] / e, p=(1 + (perm[:, b, j] >= obs[b, j]).sum()) / (N_PERM + 1)))
    print()
    return pd.DataFrame(rows), len(li)


def plot(reg, tab, kx, pdf):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(14, 9.5), layout="constrained")
    r = reg.iloc[::-1]
    ax[0, 0].barh(r.term, r.coef, xerr=1.96 * r.se, color=["#f47230" if "ring" in s else "#257de0" if "neigh" in s else "#999"
                                                         for s in r.term])
    ax[0, 0].set_title("1. Regression: effect on log(1 + cases) this month", loc="left")
    ax[0, 0].set_xlabel("coefficient (95% CI)")
    x = np.arange(len(tab))
    ax[0, 1].bar(x, tab.chance_of_cases_this_month, color="#257de0")
    ax[0, 1].set_xticks(x, tab.neighbour_cases_last_month)
    for i, q in tab.iterrows():
        ax[0, 1].text(i, q.chance_of_cases_this_month, f"{q.chance_of_cases_this_month:.1%}\n(n={q.locality_months_at_risk:,})",
                      ha="center", va="bottom", fontsize=8)
    ax[0, 1].set_xlabel("cases in the 6 nearest neighbours last month")
    ax[0, 1].set_ylim(0, tab.chance_of_cases_this_month.max() * 1.2)
    ax[0, 1].set_title("Locality with no cases for 3 months: chance of cases this month", loc="left")
    for a, nl in zip(ax[1], kx.null.unique()):
        k = kx[kx.null == nl].pivot(index="band_km", columns="lag_months", values="ratio")
        k = k.loc[[f"{lo}-{hi}" for lo, hi in zip(BANDS[:-1], BANDS[1:])]]
        im = a.imshow(k.to_numpy(), cmap="RdBu_r", vmin=0.5, vmax=1.5, aspect="auto")
        for (i, j), v in np.ndenumerate(k.to_numpy()):
            a.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8)
        a.set_xticks(range(k.shape[1]), k.columns); a.set_yticks(range(k.shape[0]), [f"{b} km" for b in k.index])
        a.set_xlabel("months between the two onsets"); a.set_title(f"2. Knox: onset pairs, observed / expected ({nl})",
                                                                   loc="left", fontsize=10)
        fig.colorbar(im, ax=a, shrink=0.8)
    for a in ax[0]:
        a.grid(alpha=.25)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.suptitle("Local spread and space-time clustering of malaria onsets, 2003-2024", x=0.02, ha="left", fontsize=13,
                 weight="bold")
    if pdf:
        fig.savefig(pdf)
    return fig


def main():
    d = load()
    xy = xy_km(d["lat"], d["lon"])
    reg, nrow = regression(d, xy)
    reg.to_csv(OUT / "spread_regression.csv", index=False, float_format="%.5g")
    print(f"Regression on {nrow:,} locality-months:\n", reg.drop(columns="note").round(4).to_string(index=False))
    tab = onset_table(d, xy)
    tab.to_csv(OUT / "onset_by_neighbours.csv", index=False, float_format="%.5g")
    print(tab.to_string(index=False))
    parts = []
    for key in ("state", "mun"):
        k, n_on = knox(d, xy, key)
        parts.append(k)
    kx = pd.concat(parts)
    kx.to_csv(OUT / "knox.csv", index=False, float_format="%.5g")
    print(f"Knox on {n_on:,} onsets:")
    print(kx.pivot_table(index=["null", "band_km"], columns="lag_months", values="ratio", sort=False).round(2).to_string())
    plot(reg, tab, kx.replace({"null": {"shuffle within mun": "shuffle within municipality"}}), OUT / "spread_tests.pdf")
    print("Wrote", OUT / "spread_tests.pdf")


if __name__ == "__main__":
    main()
