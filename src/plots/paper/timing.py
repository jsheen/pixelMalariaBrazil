"""How long case episodes last and how soon cases return: panels D and E of figure1.py.
lengths(), weekly cases 2004-2024: an episode starts with the first case after GAP case-free weeks and ends with the last case before the next
GAP case-free weeks; length = weeks from first to last case. Kaplan-Meier, episodes still open at the end of 2024 censored. GAP = 13 weeks
(3 months, as the onsets of the Knox test), with 4 and 26 as a check.
returns(), monthly cases: locality-months with at least 3 case-free months, by months since the last case: share with a case that
month, by the number of EARLIER years the locality was in the yearly top 10%. From 2008, so that each has 5 earlier years.
"""
from common import *  # noqa: F401,F403
import numpy as np
import pandas as pd
from cases_matrix import SEC, load


def episodes(H, gap):
    out = []
    for r in H:
        i = np.flatnonzero(r)
        if len(i):
            cut = np.flatnonzero(np.diff(i) > gap)
            s, e = np.r_[i[0], i[cut + 1]], np.r_[i[cut], i[-1]]
            cs = np.r_[0, np.cumsum(r)]
            out.append(np.c_[s, e, cs[e + 1] - cs[s]])
    x = np.concatenate(out)
    x = x[x[:, 0] >= gap]                                                 # start seen: enough case-free weeks before it
    return x[:, 1] - x[:, 0] + 1, x[:, 1] >= H.shape[1] - gap, x[:, 2]           # length, still open, cases


def km(L, open_):
    t = np.arange(1, L.max() + 1)
    ended, left = np.bincount(L[~open_], minlength=L.max() + 1)[1:], np.bincount(L, minlength=L.max() + 1)[1:]
    risk = len(L) - np.r_[0, np.cumsum(left)[:-1]]
    return t, np.cumprod(1 - ended / np.maximum(risk, 1))                      # share lasting longer than t weeks


def lengths(a):
    d = load()
    ids = pd.Index(d["ids"].astype(str))
    w = pd.read_csv(SEC / "twokm_weekly/locality_case_weekly.csv", dtype={"unique_id": str})
    w = w[w.unique_id.isin(ids) & w.year.between(2004, 2024) & (w.cases > 0)]
    wk = pd.read_csv(SEC / "twokm_weekly/locality_case_weekly.csv", usecols=["year", "week"]).drop_duplicates().query("2004 <= year <= 2024").sort_values(["year", "week"])
    wi = pd.MultiIndex.from_frame(wk); T = len(wi); assert T == 1095
    H = np.zeros((len(ids), T), np.int32)
    np.add.at(H, (ids.get_indexer(w.unique_id), wi.get_indexer(pd.MultiIndex.from_frame(w[["year", "week"]]))), w.cases.to_numpy())
    for gap, c, lw, ls in ((4, "#d0b071", 1.2, "-"), (26, "#a9791f", 1.2, "-"), (13, "#5a3a0e", 2, "-")):
        L, o, n = episodes(H, gap); t, S = km(L, o)
        a.step(np.r_[0.8, t], np.r_[1, S], where="post", color=c, lw=lw, label=f"{gap} weeks")
        at = lambda q: S[q - 1]  # noqa: E731
        print(f"gap {gap}: {len(L):,} episodes, {o.sum():,} open; one week only {1 - at(1):.1%}; single case {np.mean(n[~o] == 1):.1%}; median {t[S <= 0.5][0]}; "
              f"longer than 4/13/26/52/104 weeks {[round(100 * at(q), 1) for q in (4, 13, 26, 52, 104)]}; cases in episodes > 52 weeks {n[L > 52].sum() / n.sum():.1%}")
    a.set_xscale("log"); a.minorticks_off(); a.set_xticks([1, 4, 13, 52, 260], ["1", "4", "13", "52", "260"]); a.set_xlim(0.8, 700)
    a.set_ylim(0, 1); a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    a.set_xlabel("Length of episode (weeks, log scale)"); a.set_ylabel("Episodes lasting longer")
    h, l = a.get_legend_handles_labels(); a.legend([h[0], h[2], h[1]], [l[0], l[2], l[1]], title="Case-free gap", fontsize=7.2, title_fontsize=7.2, loc="upper right", bbox_to_anchor=(1.02, 1.04), borderaxespad=0, labelspacing=0.3, alignment="left")


def returns(b):
    d = load()
    C, yr = d["C"], d["year"]; N, Tm = C.shape
    K = int(np.ceil(0.1 * N)); before = np.zeros((N, Tm), int); cnt = np.zeros(N, int)
    for y in np.unique(yr):
        before[:, yr == y] = cnt[:, None]
        c = pd.Series(C[:, yr == y].sum(1)).sort_values(ascending=False, kind="stable")
        cnt[c.index[:K][c.iloc[:K] > 0]] += 1
    last = np.full((N, Tm), -10**6); cur = np.full(N, -10**6)
    for t in range(Tm):
        last[:, t] = cur; cur = np.where(C[:, t] > 0, t, cur)
    since = np.arange(Tm) - last                                                  # months since the last case (1 = last month)
    ok = (since > 3) & (since < 10**5) & (yr >= 2008)
    f = pd.DataFrame({"since": pd.cut(since[ok], [3, 6, 12, 24, 36, 60, 999], labels=["4–6", "7–12", "13–24", "25–36", "37–60", ">60"]),
                      "past": pd.cut(before[ok], [-1, 0, 2, 5, 99], labels=["Never", "1–2 years", "3–5 years", "6+ years"]), "case": C[ok] > 0})
    g = f.groupby(["past", "since"], observed=False).case.agg(["mean", "size"])
    al = f.groupby("since", observed=False).case.agg(["mean", "size"])
    print((100 * g["mean"].unstack()).round(2).to_string(), "\n", g["size"].unstack().to_string(), "\nall:", (100 * al["mean"]).round(2).to_dict())
    g.to_csv(OUT / "figure1_return.csv")
    x = np.arange(6)
    for p, c in zip(["6+ years", "3–5 years", "1–2 years", "Never"], ["#0b5345", "#1b9e8a", "#7cc7b8", "#b0d8d0"]):
        b.plot(x, 100 * g.loc[p]["mean"].to_numpy(), "-o", color=c, ms=3.5, lw=1.5, label=p)
    b.plot(x, 100 * al["mean"].to_numpy(), "--", color="black", lw=1.1, label="All")
    b.set_xticks(x, ["¼–½", "½–1", "1–2", "2–3", "3–5", ">5"]); b.set_ylim(0); b.yaxis.set_major_formatter("{x:.0f}%"); b.grid(axis="x", visible=False)
    b.set_xlabel("Years since the last case"); b.set_ylabel("Localities with a case")
    b.legend(title="Earlier years in\nthe top 10%", fontsize=7.2, title_fontsize=7.2, loc="upper right", alignment="left")
