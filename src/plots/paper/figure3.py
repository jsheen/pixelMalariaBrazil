"""Figure 3: using the weekly forecasts to choose which localities to visit, 2024, with the data available on each planning day.
    python3 src/plots/paper/figure3.py
Every Monday the top-ranked localities are visited. Cases reached: cases notified in them from that Monday to the next Sunday.
Wasted visit: a visited locality with no such case (as on the website). Ties are broken at random (seed 324).
Writes results/paper/targeting_2024.csv (shares only, no case counts).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D

from common import *  # noqa: F401,F403

SEC, KEY = Path.home() / "pixelMalariaBrazil_secrets", ["unique_id", "week"]
STYLE = {"Transformer": (ORANGE, "-", 2.0), "INLA": (BLUE, "-", 2.0), "Last year's cases": ("#6b6b6b", "-", 1.5),
         "Last week's cases": ("#ababab", "-", 1.9), "Perfect foresight": ("black", "-", 1.0)}
FS = 8.4


def load():
    a = pd.read_csv(SEC / "realtime_weekly/inla_realtime_2024_zinb2_nb.csv.gz", dtype={"unique_id": str},
                    usecols=KEY + ["eta_final", "d_other", "d_nc", "lag_rep", "window_cases"])
    t = pd.read_csv(ROOT / "results/weekly/dl/train2023_mining_nb10_4wk/realtime_2024/All_predictions.csv.gz", dtype={"unique_id": str},
                    usecols=KEY + ["expected_nc"])
    d = a.merge(t, on=KEY, validate="1:1").sort_values(KEY)
    n = d.unique_id.nunique(); assert len(d) == n * 52
    g = lambda c: d[c].to_numpy(float).reshape(n, 52)  # noqa: E731
    w = pd.read_csv(SEC / "twokm_weekly/locality_case_weekly.csv", dtype={"unique_id": str})
    last = w[w.year == 2023].groupby("unique_id").cases.sum().reindex(d.unique_id.to_numpy()[::52]).fillna(0).to_numpy(float)
    Y = g("window_cases")
    return Y, {"Transformer": g("expected_nc"), "INLA": g("eta_final") + g("d_other") + g("d_nc"),
               "Last year's cases": np.repeat(last[:, None], 52, 1), "Last week's cases": g("lag_rep"), "Perfect foresight": Y}


Y, rules = load(); n = len(Y); k = np.arange(1, n + 1); pct = 100 * k / n
tie = np.random.default_rng(324).random(Y.shape)
got = {r: np.take_along_axis(Y, np.lexsort((tie, -s), axis=0), 0) for r, s in rules.items()}
reach = {r: 100 * y.cumsum(0).sum(1) / Y.sum() for r, y in got.items()}
waste = {r: 100 * (y == 0).cumsum(0).sum(1) / (52 * k) for r, y in got.items()}
at = lambda p: int(np.ceil(p / 100 * n))  # noqa: E731
OUT.mkdir(parents=True, exist_ok=True)
tab = pd.DataFrame([(r, p, at(p), reach[r][at(p) - 1], waste[r][at(p) - 1]) for r in rules for p in (.5, 1, 2, 5, 10, 20)],
                   columns=["rule", "percent_visited", "localities", "cases_reached_pct", "visits_wasted_pct"])
tab.to_csv(OUT / "targeting_2024.csv", index=False)
print(tab.round(1).pivot(index="rule", columns="percent_visited", values=["cases_reached_pct", "visits_wasted_pct"]).to_string())



def by_state(p=5, reps=2000, least=500):
    """% of each state's cases reached by visiting the top p% of the state's own localities; transformer minus last year's cases with a 95% interval
    from resampling the state's municipalities (the lists are held fixed)."""
    ids = np.unique(pd.read_csv(SEC / "realtime_weekly/inla_realtime_2024_zinb2_nb.csv.gz", usecols=["unique_id"], dtype=str).unique_id)
    names = {"11": "Rondônia", "12": "Acre", "13": "Amazonas", "14": "Roraima", "15": "Pará", "16": "Amapá", "17": "Tocantins", "21": "Maranhão", "51": "Mato Grosso"}
    mun, uf, hit = np.array([i.split("_")[0] for i in ids]), np.array([i[:2] for i in ids]), {}
    for r, s in rules.items():
        top = np.zeros(Y.shape, bool)
        for u in names:                                                     # one list per state
            m = np.flatnonzero(uf == u); o = np.lexsort((tie[m], -s[m]), axis=0)[:int(np.ceil(p / 100 * len(m)))]; np.put_along_axis(top, m[o], True, 0)
        hit[r] = (Y * top).sum(1)
    d = pd.DataFrame(hit).assign(cases=Y.sum(1)).groupby(mun).sum(); rows, rng = [], np.random.default_rng(324)
    for u, g in d.groupby(d.index.str[:2]):
        if g.cases.sum() >= least:
            w = rng.multinomial(len(g), np.full(len(g), 1 / len(g)), reps); t = w @ g.cases; ok = t > 0
            q = np.percentile(100 * (w @ (g["Transformer"] - g["Last year's cases"]))[ok] / t[ok], [2.5, 97.5])
            rows += [(names[u], int(g.cases.sum()), int(np.ceil(p / 100 * (uf == u).sum())), r, 100 * g[r].sum() / g.cases.sum(), *q) for r in rules]
    f = pd.DataFrame(rows, columns=["state", "cases", "visits", "rule", "reached", "gain_lo", "gain_hi"])
    print(f.pivot(index=["state", "cases", "visits", "gain_lo", "gain_hi"], columns="rule", values="reached").round(1).to_string()); return f


if __name__ == "__main__":
    # the logistic baseline (own cases of the past 52 weeks, cases within 10 km in the past 4), same data and late-report adjustment; imported here
    # because these scripts import this one
    from figureS9 import STYLE
    from logistic_targeting import scores
    ids, z = scores(); assert list(map(str, ids)) == list(np.unique(pd.read_csv(SEC / "realtime_weekly/inla_realtime_2024_zinb2_nb.csv.gz", usecols=["unique_id"], dtype=str).unique_id))
    rules["Logistic baseline"] = z["adjusted"]; y = np.take_along_axis(Y, np.lexsort((tie, -z["adjusted"]), axis=0), 0)
    reach["Logistic baseline"], waste["Logistic baseline"] = 100 * y.cumsum(0).sum(1) / Y.sum(), 100 * (y == 0).cumsum(0).sum(1) / (52 * k)
    print("Logistic baseline, top 1, 2, 5, 10, 20%:", [(round(reach["Logistic baseline"][at(q) - 1], 1), round(waste["Logistic baseline"][at(q) - 1], 1)) for q in (1, 2, 5, 10, 20)])
    W, H, FS = 180, 134, 10                                                           # larger text than the SI figures, which import FS
    fig = plt.figure(figsize=(W * MM, H * MM))
    box = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])  # noqa: E731
    A, B = box(17, 61, 158, 57), box(17, 13, 158, 33)
    m = (pct <= 20) & (k >= 15)                                                      # below 15 localities the shares are too noisy to plot
    for r, (c, ls, lw) in STYLE.items():
        A.plot(waste[r][m], reach[r][m], color=c, ls=ls, lw=lw, zorder=6 if r == "Transformer" else 4)
        for p in (1, 2, 5, 10, 20):
            xy = waste[r][at(p) - 1], reach[r][at(p) - 1]
            A.plot(*xy, "o", color=c, ms=6.5, mec="white", mew=0.8, zorder=7 if r == "Transformer" else 5)
            if r == "Transformer":
                A.annotate(f"{p}%", xy, xytext=(-5, 5) if p < 20 else (7, 0), textcoords="offset points", ha="right" if p < 20 else "left",
                           va="baseline" if p < 20 else "center", fontsize=FS, color=c, weight="bold")
    dots = A.legend([tuple(Line2D([], [], marker="o", ls="", color=c, ms=5.5, mec="white", mew=0.7) for c, _, _ in STYLE.values())],
                    ["Top-ranked 1%, 2%, 5%, 10% and 20%\nof localities visited each week"], loc="lower right", bbox_to_anchor=(0.985, 0.03), borderaxespad=0,
                    fontsize=FS, frameon=True, fancybox=False, framealpha=1, edgecolor="#999", borderpad=0.6, handletextpad=0.6, handlelength=4.8,
                    handler_map={tuple: HandlerTuple(ndivide=None, pad=0)})
    dots.get_frame().set_linewidth(0.6); dots.set_zorder(8)
    A.set_xlim(-1, 100); A.set_ylim(0, 103); A.set_xticks(range(0, 101, 20)); A.set_yticks(range(0, 101, 20)); A.grid(color="#e3e3e3", lw=0.6)
    A.set_xlabel("Visits finding no cases (%)", fontsize=FS); A.set_ylabel("Cases reached (%)", fontsize=FS)

    need = {r: [int(np.argmax(reach[r] >= g)) + 1 for g in (50, 75, 90)] for r in rules}
    print("localities a week needed for 50, 75, 90% of cases", need)                 # quoted in the text

    # B: cases reached in each state when the top 5% of its own localities are visited; not shown: Maranhão (10 cases) and Tocantins (none)
    st = by_state(); order = sorted(st.state.unique()); at_state = lambda r: st[st.rule == r].set_index("state").loc[order, "reached"].to_numpy()  # noqa: E731
    for i, r in enumerate([r for r in STYLE if r != "Perfect foresight"]):
        v = at_state(r); x = np.arange(len(v)) + (i - 2) * 0.178
        B.bar(x, v, 0.166, color=STYLE[r][0])
        for a, b in zip(x, v):
            B.text(a, b + 1, f"{b:.0f}", ha="center", va="bottom", fontsize=FS - 1.6)
    B.hlines(at_state("Perfect foresight"), np.arange(len(order)) - 0.44, np.arange(len(order)) + 0.44, color="black", lw=1.6)
    B.set_xticks(range(len(order)), order); B.tick_params(axis="x", length=0); B.set_xlim(-0.55, len(order) - 0.45); B.set_ylim(0, 103); B.set_yticks(range(0, 101, 20))
    B.grid(False, axis="x"); B.grid(axis="y", color="#e3e3e3", lw=0.6); B.set_ylabel("Cases reached (%)", fontsize=FS)
    B.set_xlabel("State (top-ranked 5% of its localities visited each week)", fontsize=FS)
    for ax, a, y in ((A, "A", 118.5), (B, "B", 46)):
        ax.tick_params(labelsize=FS - 0.4); ax.set_axisbelow(True)
        fig.text(1 / W, y / H, a, fontsize=16, weight="bold", va="bottom")
    keys = list(STYLE)             # filled column by column
    fig.legend([Line2D([], [], color=STYLE[r][0], ls=STYLE[r][1], lw=STYLE[r][2] + 0.7) for r in keys],
               [{"Transformer": "Transformer model", "INLA": "INLA model"}.get(r, r) for r in keys], loc="center", bbox_to_anchor=(104 / W, 127.5 / H),
               borderaxespad=0, borderpad=0, ncol=3, fontsize=11.5, frameon=False, handlelength=2.1, columnspacing=2, handletextpad=0.6, labelspacing=0.35)
    fig.text(1.5 / W, 130 / H, "Ranked by:", fontsize=11.5, weight="bold", va="center")
    save(fig, "Figs/Main", "Figure3")
