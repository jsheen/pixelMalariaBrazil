"""Observed and predicted cases over time, monthly and weekly, in sample (to 2023) and out of sample (2024): shared by
figure2.py and figureS5.py (whole Amazon) and figureS7_S8.py (states). Reads the state_series_intervals.csv files of dl/state_series.py and
dl/state_series_inla.py. Their lo/hi are not used: they leave out the models' own uncertainty and are too narrow.
Bounds drawn instead: empirical, per state and model. Errors to 2023 are standardised, z = (observed - predicted) / sqrt(p + k p^2), k the
moment estimate of the extra variance; bounds = p + (2.5% and 97.5% quantiles of z) * sqrt(p + k p^2), cut at 0. 2024 plays no part in them.
"""
from common import *  # noqa: F401,F403
import numpy as np
import pandas as pd

RES = ROOT / "results"
RUNS = {"monthly": {"INLA": "holdout_2km/train2023_zinb2_nb10/caselags/mining", "Transformer": "dl/train2023_mining_nb10"},
        "weekly": {"INLA": "weekly/holdout_2km/train2023_fixrho_zinb2_nb10_4wk", "Transformer": "weekly/dl/train2023_mining_nb10_4wk"}}
COL = {"INLA": BLUE, "Transformer": ORANGE}


def series(step):
    out = {}
    for m, p in RUNS[step].items():
        d = pd.read_csv(RES / p / "state_series_intervals.csv").replace({"state": {"Amazônas": "Amazonas"}})
        n = 12 if step == "monthly" else d.groupby("year").period.transform("max")
        d["x"] = d.year + (d.period - 0.5) / n
        out[m] = d.sort_values(["state", "x"])
    a, b = (out[m][out[m].year == 2024].set_index(["state", "period"]).observed for m in ("INLA", "Transformer"))
    assert (a - b).abs().max() <= 1, "the two models' files hold different observed cases"
    return out


WIDE = 7.0                                                                # 2024 is drawn as wide as this many earlier years


def xpos(x):
    return np.where(x < 2024, x, 2024 + (x - 2024) * WIDE)


def bounds(d):
    d = d.copy(); p, o = d.predicted.to_numpy(float), d.observed.to_numpy(float); fit = d.year.to_numpy() < 2024
    k = max(0, ((o - p)[fit] ** 2 - p[fit]).sum() / (p[fit] ** 2).sum())
    sd = np.sqrt(np.maximum(p + k * p ** 2, 1e-9))
    lo, hi = np.quantile(((o - p) / sd)[fit], [0.025, 0.975])
    d["low"], d["high"] = np.maximum(p + lo * sd, 0), np.maximum(p + hi * sd, 0)
    d["inside"] = (o >= np.floor(d.low)) & (o <= np.ceil(d.high))
    return d


def draw(ax, runs, state, step, lw=0.7):
    """One axis, 2005 to 2024 (shaded, widened), lines and 95% bounds. Returns the highest value and the bounds' coverage."""
    ax.axvspan(2024, 2024 + WIDE, color="#f1f1f1", lw=0, zorder=0)
    top, cover = 0, []
    for m, d in runs.items():
        d = bounds(d[d.state == state]); x = xpos(d.x.to_numpy())
        ax.fill_between(x, d.low, d.high, color=COL[m], alpha=0.22, lw=0, zorder=1)
        ax.plot(x, d.predicted, color=COL[m], lw=lw, zorder=3, alpha=0.9)
        if m == "INLA":
            ax.plot(x, d["observed"], color="black", lw=lw * 1.2, zorder=2)
        top = max(top, d.high.max(), d["observed"].max())
        for s, q in (("to 2023", d[d.year < 2024]), ("2024", d[d.year == 2024])):
            cover.append((step, m, s, state, q.inside.sum(), len(q)))
    ax.set_xlim(2005, 2024 + WIDE); ax.axvline(2024, color="#777", lw=0.7, ls=(0, (3, 2)), zorder=4)
    n, tk = (12, [1, 4, 8, 12]) if step == "monthly" else (52, [1, 26, 52])
    ax.set_xticks([2005, 2010, 2015, 2020, *(2024 + (np.array(tk) - 0.5) / n * WIDE)], ["2005", "2010", "2015", "2020", *map(str, tk)])
    return top, cover


def total(ax, step):
    """The whole Amazon on one axis, ordinary scale, labelled; prints coverage, bias and correlation."""
    r = series(step)
    top, cv = draw(ax, r, "All states", step, lw=0.8)
    ax.set_ylim(0, top * 1.04); ax.yaxis.set_major_locator(plt.MaxNLocator(4, integer=True)); ax.yaxis.set_major_formatter("{x:,.0f}")
    ax.set_ylabel(f"{step.capitalize()} cases", fontsize=7.5)
    tr = ax.get_xaxis_transform()
    for x, t in ((2014.5, "Year"), (2024 + WIDE / 2, "Month of 2024" if step == "monthly" else "Week of 2024")):
        ax.annotate(t, (x, 0), xycoords=tr, xytext=(0, -15), textcoords="offset points", ha="center", va="top", fontsize=7.5)
    for x, t, ha in ((2023.8, "In sample", "right"), (2024.2, "Out of sample", "left")):
        ax.text(x, 0.97, t, transform=tr, ha=ha, va="top", fontsize=7.2, color="#555")
    print([(c[1], c[2], f"{c[4]}/{c[5]} inside") for c in cv])
    for m, d in r.items():
        for s, q in d[d.state == "All states"].groupby("sample"):
            print(f"{step} {m} {s} {q.year.min()}-{q.year.max()}: predicted/observed {q.predicted.sum() / q.observed.sum():.3f}, r {q.observed.corr(q.predicted):.3f}")


def key(fig, x, y, fs=7.5):
    """Legend line: observed, INLA, transformer."""
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, lw=1.5) for c in ("black", BLUE, ORANGE)]
    fig.legend(h, ["Observed", "INLA", "Transformer"], loc="center", bbox_to_anchor=(x, y), ncol=3, fontsize=fs, handlelength=1.6, columnspacing=1.6)
