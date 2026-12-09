"""Do the same localities carry the cases every year, or does malaria move around? Raw monthly cases, 2km localities.

    python analysis/persistence.py      -> results/persistence/{persistence_by_year.csv, persistence.pdf}
Per year: localities holding 90% of the cases; overlap of the top 1% (by cases) with the previous year's and the first year's (2003);
share of the top 1% that had no cases in the three years before (new hotspots); chance that a top-decile locality is
top decile next year; case-weighted centre of the cases (lat/lon). Uses only the page's localities (app_data.js).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEC = Path.home() / "pixelMalariaBrazil_secrets"
OUT = ROOT / "results/persistence"


SHARES = (50, 75, 90, 95, 99)              # page 1, top right: localities holding this % of the year's cases
HORIZONS = (1, 2, 3, 5, 10, 15)              # page 1, bottom left: top 10% again this many years later


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s = (ROOT / "app/data/app_data.js").read_text()
    locs = pd.DataFrame(json.loads(s[s.index("{"):s.rindex("}") + 1])["locs"])[["id", "state", "lat", "lon"]]
    codes = pd.read_csv(SEC / "app_locality_codes.csv", usecols=["code", "unique_id"], dtype=str)
    locs = locs.merge(codes, left_on="id", right_on="code")
    m = pd.read_csv(SEC / "twokm/merged.csv", usecols=["year", "unique_id", "cases"], dtype={"unique_id": str})
    y = m[m.unique_id.isin(locs.unique_id)].groupby(["unique_id", "year"]).cases.sum().unstack(fill_value=0)
    years = [c for c in y.columns if c <= 2024]
    y = y[years]
    ll = locs.set_index("unique_id").loc[y.index]
    n = len(y); k1 = int(np.ceil(0.01 * n)); k10 = int(np.ceil(0.10 * n))
    top = {yr: set(y[yr].nlargest(k1).index) for yr in years}
    dec = {yr: set(y[yr].nlargest(k10).index) for yr in years}
    rows = []
    for i, yr in enumerate(years):
        c = y[yr].sort_values(ascending=False)
        n90 = int((c.cumsum() < 0.9 * c.sum()).sum()) + 1
        prev3 = y[years[max(0, i - 3):i]].sum(axis=1) if i >= 3 else None
        w = y[yr] / y[yr].sum()
        more = {f"localities_for_{q}pct_of_cases": int((c.cumsum() < q / 100 * c.sum()).sum()) + 1 for q in SHARES if q != 90}
        more.update({f"top10_stays_{h}y": len(dec[yr] & dec[years[i + h]]) / k10 if i + h < len(years) else np.nan
                     for h in HORIZONS})
        rows.append(dict(**more,
            year=yr, cases=int(c.sum()), localities_with_cases=int((c > 0).sum()),
            localities_for_90pct_of_cases=n90, share_of_cases_top1pct=c.iloc[:k1].sum() / c.sum(),
            top1_overlap_prev_year=len(top[yr] & top[years[i - 1]]) / k1 if i else np.nan,
            top1_overlap_first_year=len(top[yr] & top[years[0]]) / k1,
            top1_new_hotspots=(prev3[list(top[yr])] == 0).mean() if prev3 is not None else np.nan,
            top10_stays_next_year=len(dec[yr] & dec[years[i + 1]]) / k10 if i + 1 < len(years) else np.nan,
            centre_lat=(w * ll.lat).sum(), centre_lon=(w * ll.lon).sum()))
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "persistence_by_year.csv", index=False, float_format="%.4g")
    pd.set_option("display.width", 200)
    print(r.drop(columns=["centre_lat", "centre_lon"]).round(2).to_string(index=False))
    print(r[["year", "centre_lat", "centre_lon"]].round(2).T.to_string(header=False))

    figure(r, k1, years[0]).savefig(OUT / "persistence.pdf")
    by_year, by_count, share_by_year, ever = churn_tables(y, years)
    by_year.to_csv(OUT / "churn_by_year.csv", index=False)
    by_count.assign(localities_with_any_case=ever).to_csv(OUT / "churn_by_years_in_top10.csv", index=False, float_format="%.4g")
    share_by_year.to_csv(OUT / "churn_share_by_year.csv", index=False, float_format="%.4g")
    past_tables(y, years).to_csv(OUT / "past_share_by_year.csv", index=False, float_format="%.4g")
    for share in (0.01, 0.05, 0.10):
        dt = decay_table(y, years, share)
        dt.to_csv(OUT / f"top{share * 100:.0f}_decay.csv", index=False, float_format="%.4g")
        w, fast, slow, _ = decay_fit(dt)
        print(f"Top {share:.0%} decay fit: {w:.3f} * exp(-k / {fast:.2f}) + {1 - w:.3f} * exp(-k / {slow:.2f})")
    print("Wrote", OUT / "persistence.pdf")


def figure(r, k1, first):
    """The 4-panel figure from the per-year table r (k1 = localities in the top 1%)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    ax[0, 0].plot(r.year, r.top1_overlap_prev_year, "o-", label="same as previous year")
    ax[0, 0].plot(r.year, r.top1_overlap_first_year, "o-", label=f"same as {first}")
    ax[0, 0].plot(r.year, r.top1_new_hotspots, "o-", label="no cases in the 3 years before")
    ax[0, 0].set_title(f"Top 1% of localities by cases ({k1}): share that are…", loc="left"); ax[0, 0].legend(frameon=False)
    blues = plt.get_cmap("Blues")
    for k, q in enumerate(SHARES):
        c = f"localities_for_{q}pct_of_cases"
        if c not in r:
            continue
        if q == 90:                                                        # as page 3's orange line
            ax[0, 1].plot(r.year, r[c], "o--", color="#f47230", ms=3, label="90% (page 3's set)")
        else:
            ax[0, 1].plot(r.year, r[c], "o-", color=blues(0.35 + 0.65 * k / (len(SHARES) - 1)), ms=3, label=f"{q}%")
    ax[0, 1].set_title("Fewest localities holding this share of the year's cases", loc="left")
    h_, l_ = ax[0, 1].get_legend_handles_labels()
    ax[0, 1].legend(h_[::-1], l_[::-1], frameon=False, fontsize=8, ncol=1, loc="center left", bbox_to_anchor=(1.0, 0.5))
    greys = plt.get_cmap("viridis")
    for k, h in enumerate(HORIZONS):
        c = f"top10_stays_{h}y"
        if c in r:
            ax[1, 0].plot(r.year, r[c], "o-", ms=3, color=greys(k / (len(HORIZONS) - 1) * 0.9),
                          label="next year" if h == 1 else f"{h} years later")
    ax[1, 0].set_title("Top 10% this year that are top 10% again…", loc="left")
    ax[1, 0].legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    sc = ax[1, 1].scatter(r.centre_lon, r.centre_lat, c=r.year, cmap="viridis")
    ax[1, 1].plot(r.centre_lon, r.centre_lat, color="#bbb", lw=.8, zorder=0)
    for _, q in r.iloc[[0, -1]].iterrows():
        ax[1, 1].annotate(int(q.year), (q.centre_lon, q.centre_lat), fontsize=8)
    ax[1, 1].set_title("Case-weighted centre of the cases, by year", loc="left"); cb = fig.colorbar(sc, ax=ax[1, 1]); cb.set_ticks(r.year[::3].tolist()); cb.set_ticklabels([str(int(v)) for v in r.year[::3]])
    from matplotlib.ticker import MaxNLocator
    for a in ax.flat[:3]:
        a.xaxis.set_major_locator(MaxNLocator(integer=True))       # whole years
    for a in ax.flat:
        a.grid(alpha=.25)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    ax[0, 1].set_ylim(bottom=0)
    for a in (ax[0, 0], ax[1, 0]):                   # shares: room above 1 so no point is clipped
        a.set_ylim(-0.03, 1.05)
    ax[1, 1].margins(0.08)
    fig.tight_layout()
    return fig


def decay_table(y, years, share=0.01):
    """For every start year: share of its top `share` of localities that are still in the top `share` k years later."""
    k1 = int(np.ceil(share * len(y)))
    top = {yr: set(y[yr].nlargest(k1).index) for yr in years}
    rows = [dict(start=a, lag=b - a, still_top=len(top[a] & top[b]) / k1) for a in years for b in years if b > a]
    return pd.DataFrame(rows)


def decay_fit(d):
    """Two-speed decay fitted to all start years: still_top = w * exp(-lag / fast) + (1 - w) * exp(-lag / slow).
    (One exponential with a floor fitted badly: a quick drop in the first years, then a slow decline that goes on.)"""
    from scipy.optimize import least_squares
    f = lambda p, k: p[0] * np.exp(-k / p[1]) + (1 - p[0]) * np.exp(-k / p[2])  # noqa: E731
    r = least_squares(lambda p: f(p, d.lag.to_numpy()) - d.still_top.to_numpy(), [0.5, 1.0, 10.0],
                      bounds=([0, 0.05, 0.5], [1, 20, 200]))
    w, fast, slow = r.x
    if fast > slow:
        w, fast, slow = 1 - w, slow, fast
    return w, fast, slow, (lambda k: f([w, fast, slow], k))


def decay_figure(tables, n_loc, starts=None):
    """One panel per top share ({share: decay_table}): a curve per start year (all by default), and the two-speed fit."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(tables), figsize=(17, 6.2), layout="constrained", sharey=True)
    starts = sorted(starts or next(iter(tables.values())).start.unique())
    cmap, norm = plt.get_cmap("viridis"), plt.Normalize(min(starts), max(starts))
    fits = []
    for ax, (share, d) in zip(np.atleast_1d(axes), tables.items()):
        w, fast, slow, curve = decay_fit(d)
        fits.append((share, w, fast, slow))
        for a in starts:
            x = d[d.start == a]
            if len(x):
                ax.plot(x.lag, x.still_top, "-o", ms=2.2, lw=0.9, color=cmap(norm(a)), alpha=.85)
        lag = np.linspace(0, d.lag.max(), 200)
        ax.plot(lag, curve(lag), "k--", lw=1.6, label="fit, all start years")
        ax.set_title(f"Top {share:.0%} ({int(np.ceil(share * n_loc)):,} localities)\n"
                     f"fit: {w:.2f}·exp(−t/{fast:.1f}) + {1 - w:.2f}·exp(−t/{slow:.0f})", loc="left", fontsize=10)
        ax.set_xlabel("years after the start year"); ax.set_ylim(0, 1.02); ax.set_xlim(0, d.lag.max() + 0.5)
        ax.set_xticks(range(0, int(d.lag.max()) + 1, 2))                      # whole years
        ax.grid(alpha=.25)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("share of the start year's top localities still in the top")
    axes[0].legend(frameon=False, loc="upper right")
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, shrink=0.8, label="start year")
    cb.set_ticks(starts[::4]); cb.set_ticklabels([str(int(v)) for v in starts[::4]])
    fig.suptitle("How fast the top localities turn over: a quick drop within about a year, then a slow decline",
                 x=0.02, ha="left", fontsize=13, weight="bold")
    fig.supxlabel("Top = the localities with the most cases in a year. Fit (dashed, to every start year 2003-2023): a "
                  "transient part that falls by a factor e (to 37%) in the first number of years, and a persistent core "
                  "that does so in the second.", fontsize=8.5, color="#555", x=0.02, ha="left")
    return fig

def churn_tables(y, years):
    """(by_year, by_count): how many localities have ever been in the high-burden set (yearly top 10%, or the fewest
    localities holding 90% of the year's cases) up to each year; and localities grouped by their years in the top 10%."""
    n = len(y); k10 = int(np.ceil(0.1 * n))
    u10, u90, rows = set(), set(), []
    count = pd.Series(0, index=y.index)
    for yr in years:
        c = y[yr].sort_values(ascending=False, kind="stable")
        top10 = set(c.index[:k10][c.iloc[:k10] > 0])
        n90 = int((c.cumsum() < 0.9 * c.sum()).sum()) + 1
        u10 |= top10; u90 |= set(c.index[:n90]); count[list(top10)] += 1
        rows.append(dict(year=yr, set90=n90, ever_in_set90=len(u90), top10=len(top10), ever_in_top10=len(u10)))
    yearly = y[years].sum(axis=0)
    grp, by_yr = [], []
    groups = [(0, 0), (1, 2), (3, 5), (6, 10), (11, 15), (16, len(years))]
    for lo, hi in groups:
        k = count.index[(count >= lo) & (count <= hi)]
        sh = y.loc[k, years].sum(axis=0) / yearly                 # share of each year's cases (years weigh equally)
        lab = "never" if hi == 0 else f"{lo}-{hi}"
        grp.append(dict(years_in_top10=lab, localities=len(k), mean_share_of_yearly_cases=sh.mean()))
        by_yr.append(pd.DataFrame({"year": years, "years_in_top10": lab, "share_of_cases": sh.to_numpy()}))
    return pd.DataFrame(rows), pd.DataFrame(grp), pd.concat(by_yr), int((y[years].sum(axis=1) > 0).sum())


def churn_figure(by_year, by_count, share_by_year, n_years, ever_cases=None, past=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    fig, ax = plt.subplots(1, 3 if past is not None else 2, figsize=(22 if past is not None else 15, 6.5), layout="constrained")
    if past is not None:
        past_figure(past, ax[2], p_null=(by_year.top10.max() / ever_cases) if ever_cases else 0.1)
    a = ax[0]
    yr, ever, now = by_year.year.to_numpy(), by_year.ever_in_set90.to_numpy(), by_year.set90.to_numpy()
    allnew = np.cumsum(now)                                              # if every year's set were all new localities
    if ever_cases:
        allnew = np.minimum(allnew, ever_cases)
    a.plot(yr, allnew, ":", color="#999", lw=1.5, label="if every year's set were all new localities")
    a.plot(yr, ever, "o-", color="#257de0", lw=2, label="different localities ever in the set, 2003 to that year")
    a.plot(yr, now, "o--", color="#f47230", ms=3, label="in that year's set (= the line if the set never changed)")
    for i in (0, len(yr) - 1):
        a.annotate(f"{ever[i]:,}", (yr[i], ever[i]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5,
                   color="#257de0")
    if ever_cases:
        a.axhline(ever_cases, color="#bbb", lw=1)
        a.text(yr[0], ever_cases, f"  localities with any case 2003-2024: {ever_cases:,}", va="bottom", fontsize=8.5, color="#666")
    a.set_ylim(0, (ever_cases or allnew.max()) * 1.08)
    a.xaxis.set_major_locator(MaxNLocator(integer=True))
    a.set_ylabel("localities"); a.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 0.93), fontsize=9)
    a.set_title("Localities holding 90% of each year's cases: mostly the same, about 200 new a year", loc="left", fontsize=10)
    b = ax[1]
    labs = by_count.years_in_top10.tolist()
    piv = share_by_year.pivot(index="year", columns="years_in_top10", values="share_of_cases")[labs[::-1]]
    cols = dict(zip(labs, ["#dddddd", "#c6dbef", "#9ecae1", "#6baed6", "#3182bd", "#08519c"]))
    n = by_count.set_index("years_in_top10")
    b.stackplot(piv.index, piv.T.to_numpy(), colors=[cols[c] for c in piv.columns],
                labels=[f"{c} years: {n.localities[c]:,} localities, mean {n.mean_share_of_yearly_cases[c]:.0%} of cases"
                        if c != "never" else f"never: {n.localities[c]:,} localities, mean {n.mean_share_of_yearly_cases[c]:.0%}"
                        for c in piv.columns])
    b.set_ylim(0, 1); b.set_xlim(piv.index.min(), piv.index.max())
    b.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    b.xaxis.set_major_locator(MaxNLocator(integer=True))
    b.set_ylabel("share of that year's cases")
    h, l_ = b.get_legend_handles_labels()
    b.legend(h[::-1], l_[::-1], title=f"years in the top 10% (of {n_years})", frameon=True, framealpha=.9, fontsize=8.5,
             title_fontsize=8.5, loc="lower left")
    b.set_title("…but a fixed core carries much of each year's burden", loc="left", fontsize=10)
    for a_ in ax[:2]:
        a_.grid(alpha=.25)
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
    fig.suptitle("A travelling fringe around a fixed core\n\n", x=0.02, ha="left", fontsize=13, weight="bold")
    fig.text(0.02, 0.955, "Core and fringe: localities already in the top 10% for 11+ earlier years hold roughly 40-45% of each year's "
             "cases from 2014 on, far above the near-zero chance level (right panel, below the lowest dashed line), while a steady "
             "30-40% comes from newer hotspots.\nSo the core is stable, but the fringe keeps shifting.", fontsize=10, color="#222",
             ha="left", va="top", style="italic")
    fig.supxlabel("Left: the set = the fewest localities holding 90% of the year's cases. Grey dotted line capped at the localities with any case.\n"
                  "Right: top 10% = the 1,523 localities with the most cases in a year; each year's cases split by how many of the years the locality was in the "
                  "top 10%; every year counts equally (mean = average over years). Third: the same split, but by the years in the top 10% "
                  "BEFORE that year (from 2003), so it uses only the past; early years can't have many years before.\nDashed: the group boundaries "
                  "if each year's top 10% were a random draw from the localities with any case (no persistence; years before ~ Binomial(years so far, "
                  "1,523 / localities with any case)). Read each dashed line against the colour edge it pairs with: e.g. the lowest dashed line is where "
                  "the dark '11 or more' band would end by chance.",
                  fontsize=8.5, color="#555", x=0.02, ha="left")
    return fig


PAST = [(0, 0, "never before"), (1, 1, "1"), (2, 3, "2-3"), (4, 6, "4-6"), (7, 10, "7-10"), (11, 99, "11 or more")]


def past_tables(y, years):
    """Each year's cases split by how many EARLIER years (from the first) the locality was in the yearly top 10%
    (ties in unique_id order, as churn_tables). Looks only backward, so every year's split uses what was known then."""
    n = len(y); k10 = int(np.ceil(0.1 * n))
    before = pd.Series(0, index=y.index); rows = []
    for yr in years:
        c = y[yr]; tot = c.sum()
        for lo, hi, lab in PAST:
            k = (before >= lo) & (before <= hi)
            rows.append(dict(year=yr, years_before_in_top10=lab, share_of_cases=c[k].sum() / tot, localities_with_cases=int((c[k] > 0).sum())))
        cs = c.sort_values(ascending=False, kind="stable")
        top = cs.index[:k10][cs.iloc[:k10] > 0]
        before[top] += 1
    return pd.DataFrame(rows)


def past_figure(d, ax=None, p_null=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, PercentFormatter
    labs = [l for *_, l in PAST]
    piv = d.pivot(index="year", columns="years_before_in_top10", values="share_of_cases")[labs[::-1]]
    piv = piv.iloc[1:]                                                  # the first year has no past
    cols = dict(zip(labs, ["#fdae6b", "#c6dbef", "#9ecae1", "#6baed6", "#3182bd", "#08519c"]))
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(11, 6.5), layout="constrained")
    ax.stackplot(piv.index, piv.T.to_numpy(), colors=[cols[c] for c in piv.columns],
                 labels=[f"{c} year{'s' if c not in ('1', 'never before') else ''}" if c != "never before" else "never before"
                         for c in piv.columns])
    if p_null:                                    # no persistence: each year's top 10% a random draw, so the number of
        from math import comb                     # earlier years in it is Binomial(years so far, p_null)
        y0 = int(d.year.min()); yrs = piv.index.to_numpy()
        bands = [(lo, hi) for lo, hi, l in PAST][::-1]                  # bottom to top, as the stack
        cum = []
        for yr in yrs:
            n = int(yr - y0); pmf = [comb(n, k) * p_null ** k * (1 - p_null) ** (n - k) for k in range(n + 1)]
            acc, c_ = 0.0, []
            for lo, hi in bands[:-1]:
                acc += sum(pmf[lo:min(hi, n) + 1]); c_.append(acc)
            cum.append(c_)
        cum = np.array(cum)
        for j in range(cum.shape[1]):
            ax.plot(yrs, cum[:, j], "--", color="#222", lw=1.1, label="no persistence (random top 10% each year)" if j == 0 else None)
        box = dict(boxstyle="round,pad=0.3", fc="white", ec="#999", lw=0.6, alpha=0.92)
        i = min(3, len(yrs) - 1)                                       # the top line: where "never before" would start
        ax.annotate(f"If random: above this line = cases from localities never in the top 10% before.\n"
                    f"Starts near {p_null:.0%} (one earlier year: {1 - p_null:.0%} never picked) and rises\n"
                    f"as each extra year is another chance to be picked ({1 - p_null:.3f}^years).\n"
                    f"It doesn't rise by {p_null:.1%} a year and reach 100%: random picks can repeat, so each year adds\n"
                    f"{p_null:.1%} of those not yet picked: {1 - (1 - p_null) ** 5:.0%} after 5 years, "
                    f"{1 - (1 - p_null) ** 10:.0%} after 10, {1 - (1 - p_null) ** 21:.0%} after 21.",
                    (yrs[i], cum[i, -1]), xytext=(yrs[0] + 3.2, 0.10), fontsize=7.5, ha="left", va="bottom", bbox=box,
                    arrowprops=dict(arrowstyle="->", color="#222", lw=0.8))
        one = d[(d.year == yrs[-1]) & (d.years_before_in_top10 == "1")].share_of_cases.iloc[0]
        k = min(10, len(yrs) - 1)                                      # the second line from the top: where "1" would start
        ax.annotate(f"If random: between this line and the top one = cases from localities in the top 10%\n"
                    f"exactly once before (~{cum[-1, -1] - cum[-1, -2]:.0%} in {yrs[-1]}; actual: {one:.0%})",
                    (yrs[k], cum[k, -2]), xytext=(yrs[0] + 0.3, 0.885), fontsize=7.5, ha="left", va="bottom", bbox=box,
                    arrowprops=dict(arrowstyle="->", color="#222", lw=0.8))
        last = d[(d.year == yrs[-1]) & (d.years_before_in_top10 == "11 or more")].share_of_cases.iloc[0]
        ax.annotate(f"If random: below this line = '11 or more' (~{cum[-1, 0]:.0%} in {yrs[-1]});\nactual: {last:.0%}",
                    (yrs[-2], cum[-2, 0]), xytext=(yrs[-1] - 9.5, 0.30), fontsize=7.5, ha="left", va="bottom", bbox=box,
                    arrowprops=dict(arrowstyle="->", color="#222", lw=0.8))
    ax.set_ylim(0, 1); ax.set_xlim(piv.index.min(), piv.index.max())
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0)); ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("share of that year's cases")
    h, l_ = ax.get_legend_handles_labels()
    k = [i for i, t in enumerate(l_) if t.startswith("no persistence")]
    order = [i for i in range(len(l_)) if i not in k][::-1] + k
    h, l_ = [h[i] for i in order], [l_[i] for i in order]
    ax.legend(h, l_, title="years in the top 10% before this year", frameon=True, framealpha=.9, fontsize=8.5,
              title_fontsize=8.5, loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.grid(alpha=.25)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    if not own:
        ax.set_title("Each year's cases by the locality's past: years in the top 10% before", loc="left", fontsize=10)
        return ax
    fig.suptitle("Where each year's cases come from: localities with a past in the top 10%, or new ones",
                 x=0.02, ha="left", fontsize=13, weight="bold")
    fig.supxlabel(f"Top 10% = the localities with the most cases in a year. Counts start in {d.year.min()}, so early years "
                  "can't have many years before; read the later years for the long view. Every year counts equally.",
                  fontsize=8.5, color="#555", x=0.02, ha="left")
    return fig


if __name__ == "__main__":
    main()
