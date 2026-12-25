"""Figure S9: cases reached and visits finding no cases by the share of localities visited each week of 2024, with the data available
at the time (A, B; as Figure 3) and with final case counts (C, D). Bands: 95% intervals from 1,000 resamples of the municipalities.
    python3 src/plots/paper/figureS9.py            # table results/paper/targeting_intervals.csv is reused if there; delete to recompute
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import figure3 as F
import forecast_performance as P
from common import *  # noqa: F401,F403

REPS, JOBS = 1000, 5
STYLE = {k: F.STYLE[k] for k in ("Transformer", "INLA")} | {"Logistic baseline": ("#8e44ad", "-", 1.6)} | {k: v for k, v in F.STYLE.items() if k not in ("Transformer", "INLA")}
GRID = np.r_[0.1, 0.25, 0.5, 0.75, np.arange(1, 5, 0.5), np.arange(5, 21)] / 100                # shares of localities visited
SETTINGS, RULES = ("at the time", "final counts"), list(STYLE)
TABLE = OUT / "targeting_intervals.csv"


def inputs():
    """Per setting: cases (localities x weeks) and every rule's score; municipality number of each locality."""
    data, ids = P.weekly_2024()
    Y = data[P.INLA]["cases"].to_numpy(float); assert Y.shape == F.Y.shape and not np.isnan(Y).any()
    lag = pd.read_csv(P.SRC[P.DL], dtype={"unique_id": str}, usecols=["unique_id", "week", "cases_lag1"]).pivot(index="unique_id", columns="week", values="cases_lag1")
    final = {"Transformer": data[P.DL]["expected"].to_numpy(), "INLA": data[P.INLA]["expected"].to_numpy(), "Last year's cases": F.rules["Last year's cases"],
             "Last week's cases": lag.loc[ids].to_numpy(float), "Perfect foresight": Y}
    from logistic_targeting import scores                                        # here, because that script imports this one
    ref, z = scores(); assert list(ref) == list(ids)
    codes, mun = np.unique([i.split("_")[0] for i in ids], return_inverse=True)
    return {"at the time": (F.Y, {**F.rules, "Logistic baseline": z["adjusted"]}), "final counts": (Y, {**final, "Logistic baseline": z["final"]})}, len(codes), mun


def shares(w, ranked):
    """(settings x rules, 2, budgets): % of cases reached and % of visits wasted, with locality weights w; k may split a locality's copies."""
    k, out = np.ceil(GRID * w.sum() - 1e-9), np.empty((len(ranked), 2, len(GRID)))
    for a, (order, y) in enumerate(ranked):
        got = zero = 0.0
        ww = w[order]; cw, cy, cz = np.cumsum(ww, 1), np.cumsum(ww * y, 1), np.cumsum(ww * (y == 0), 1)
        for m in range(len(cw)):
            got = got + np.interp(k, cw[m], cy[m]); zero = zero + np.interp(k, cw[m], cz[m])
        out[a] = 100 * got / cy[:, -1].sum(), 100 * zero / (len(cw) * k)
    return out


def prepare():
    sets, nm, mun = inputs(); ranked = []
    for s in SETTINGS:
        Y, rules = sets[s]
        for r in RULES:
            o = np.lexsort((F.tie, -rules[r]), axis=0); ranked.append((o.T, np.take_along_axis(Y, o, 0).T))
    return ranked, nm, mun


def start():
    global STATE
    STATE = prepare()


def resample(seeds):
    ranked, nm, mun = STATE
    return np.stack([shares(np.random.default_rng(s).multinomial(nm, np.full(nm, 1 / nm)).astype(float)[mun], ranked) for s in seeds])


def table():
    if TABLE.exists():
        return pd.read_csv(TABLE)
    start(); est = shares(np.ones(F.n), STATE[0])
    with ProcessPoolExecutor(JOBS, initializer=start) as ex:
        B = np.concatenate(list(ex.map(resample, np.array_split(324_000 + np.arange(REPS), JOBS * 4))))
    names = [(s, r) for s in SETTINGS for r in RULES]; rows = []

    def add(s, r, e, b):
        lo, hi = np.percentile(b, [2.5, 97.5], axis=0)
        rows.extend((s, r, v, g, e[i, j], lo[i, j], hi[i, j]) for i, v in enumerate(("reached", "wasted")) for j, g in enumerate(GRID))
    for a, (s, r) in enumerate(names):
        add(s, r, est[a], B[:, a])
    for s in SETTINGS:
        t = names.index((s, "Transformer"))
        for r in RULES[1:-1]:
            q = names.index((s, r)); add(s, f"Transformer - {r}", est[t] - est[q], B[:, t] - B[:, q])
    d = pd.DataFrame(rows, columns=["setting", "rule", "measure", "budget", "estimate", "lo95", "hi95"]); d.to_csv(TABLE, index=False, float_format="%.5g")
    return d


def main():
    d = table()
    print(d[np.isclose(d.budget, 0.05)].round(1).to_string(index=False))
    W, H, FS = 180, 151, F.FS
    fig = plt.figure(figsize=(W * MM, H * MM))
    for let, x, y, s, v in (("A", 15, 79, SETTINGS[0], "reached"), ("B", 107, 79, SETTINGS[0], "wasted"), ("C", 15, 11, SETTINGS[1], "reached"), ("D", 107, 11, SETTINGS[1], "wasted")):
        ax = fig.add_axes([x / W, y / H, 70 / W, 48 / H])
        for r, (c, ls, lw) in STYLE.items():
            q = d[(d.setting == s) & (d.rule == r) & (d.measure == v)]; g = 100 * q.budget
            if r != "Perfect foresight":
                ax.fill_between(g, q.lo95, q.hi95, color=c, alpha=0.15, lw=0)
            ax.plot(g, q.estimate, color=c, ls=ls, lw=lw, zorder=4 if ls == "-" else 3)
        ax.set_xlim(0, 20); ax.set_ylim(0, 103); ax.set_xticks(range(0, 21, 5)); ax.set_yticks(range(0, 101, 20)); ax.set_axisbelow(True)
        ax.set_xlabel("Top-ranked localities visited each week (%)", fontsize=FS)
        ax.set_ylabel("Cases reached (%)" if v == "reached" else "Visits finding no cases (%)", fontsize=FS)
        ax.grid(color="#e3e3e3", lw=0.6); ax.tick_params(labelsize=FS - 0.4)
        ax.text(0, 1.03, "Data available at the time" if s == SETTINGS[0] else "Final case counts", transform=ax.transAxes, fontsize=FS, color="#555", va="bottom")
        fig.text((x - 14) / W, (y + 49) / H, let, fontsize=14, weight="bold", va="bottom")
    names = [{"Transformer": "Transformer model", "INLA": "INLA model"}.get(r, r) for r in STYLE]
    fig.legend([Line2D([], [], color=c, ls=ls, lw=lw + 0.3) for c, ls, lw in STYLE.values()], names, loc="center left", bbox_to_anchor=(26 / W, 145 / H),
               borderaxespad=0, borderpad=0, ncol=3, fontsize=8.8, frameon=False, handlelength=1.6, columnspacing=2.0, handletextpad=0.4)
    fig.text(1.5 / W, 145 / H, "Ranked by:", fontsize=9, weight="bold", va="center")
    save(fig, "Figs/Supplementary", "FigureS9")


if __name__ == "__main__":
    main()
