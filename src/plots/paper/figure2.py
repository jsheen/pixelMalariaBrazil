"""Figure 2: what drives the weekly forecasts (A: how far each input moves the transformer's predictions; B: INLA's covariate effects), the
weekly fit for the whole Amazon, in sample running on into 2024 (C). Precision-recall curves: figureS10.py. A reads the saved output of
dl/neighbours/explain_weekly_nb.py. importance() is used by figureS5.py.   python3 src/plots/paper/figure2.py
"""
from fits import COL, key, total
from common import *  # noqa: F401,F403
import json

import numpy as np
from matplotlib.lines import Line2D
import pandas as pd

F = ROOT / "results/weekly/holdout_2km/train2023_fixrho_zinb2_nb10_4wk/All_locality.csv"
CASES = [("log_cases_lag1", "Own cases, last week"), ("log_cases_m52", "Own mean cases, 52 weeks"),
         ("zero_lag1", "No own cases last week"), ("z_nb10_log_lag1", "Cases within 10 km, 4 weeks"),
         ("z_nb10_change", "Change in cases within 10 km")]
ENV = [("z_forest_area_prop", "Forest cover"), ("z_protected_prop", "Protected area"),
       ("z_primary_prop_lag1", "Primary deforestation"), ("z_secondary_prop_lag1", "Secondary deforestation"),
       ("z_deforestation_change_52wk_period_primary", "Change in primary deforestation"),
       ("z_edge_change_lag1", "Change in forest edge"), ("z_primary_prop_lag1:z_forest_area_prop", "Primary deforestation × forest"),
       ("z_mine_map_w10", "Mapped mining nearby"), ("z_mine_alerta_w10", "Recent mining alerts nearby"),
       ("z_unpaved_km", "Unpaved roads"), ("z_paved_km", "Paved roads"), ("z_population", "Population")]
LABEL = {"Roads, population, protected areas": "Roads, population,\nprotected areas", "Forest and deforestation": "Forest and\ndeforestation",
         "Temperature and rainfall": "Temperature\nand rainfall", "Own recent cases": "Own recent\ncases", "Cases within 10 km": "Cases within\n10 km",
         "Locality effect": "Locality\neffect"}
W, H = 200, 166                                                        # wider than the other figures (180 mm)


def letter(fig, a, x, y):
    fig.text(x / W, y / H, a, fontsize=14, weight="bold", va="bottom", ha="left")


def enlarge(fig, k=1.2):
    """Scale every text but the panel letters, so that it stays readable when the figure is printed at 180 mm."""
    fig.canvas.draw()                                                    # creates the tick labels
    for ax in fig.axes:
        ax.tick_params(axis="x", labelsize=ax.get_xticklabels()[0].get_fontsize() * k); ax.tick_params(axis="y", labelsize=ax.get_yticklabels()[0].get_fontsize() * k)
        for t in (*ax.texts, ax.xaxis.label, ax.yaxis.label):
            t.set_fontsize(t.get_fontsize() * k)
            if hasattr(t, "xyann"):
                t.xyann = (t.xyann[0], t.xyann[1] * k)                    # axis names placed by hand (fits.total)
    for leg in fig.legends:
        for t in leg.get_texts():
            t.set_fontsize(t.get_fontsize() * k)


def effects(ax, file=F, cases=CASES, env=ENV, xlim=(0.72, 2.35)):
    d = pd.read_csv(file).set_index("term")
    left = [t for t in d.index if t not in dict(cases + env)]
    print("Not shown:", [t for t in left if not t.startswith("factor(year)")], "+ year effects")
    right = ax.get_yaxis_transform()
    yy, ticks, labels = 0, [], []
    for head, terms in (("Case history", cases), ("Environment, access, people", env)):
        ax.text(-0.02, yy, head, transform=right, ha="right", va="center", fontsize=7.2, weight="bold")
        yy -= 1
        for t, lab in terms:
            r = d.loc[t]
            c = GREY if r.IRR_lower <= 1 <= r.IRR_upper else BLUE
            ax.hlines(yy, r.IRR_lower, r.IRR_upper, color=c, lw=1.3); ax.scatter(r.IRR, yy, color=c, s=11, zorder=3)
            k = 3 if max(abs(r.IRR - 1), r.IRR_upper - r.IRR_lower) < 0.03 else 2
            ax.text(1.03, yy, f"{r.IRR:.{k}f} ({r.IRR_lower:.{k}f}–{r.IRR_upper:.{k}f})", transform=right, va="center", fontsize=6.6)
            ticks.append(yy); labels.append(lab); yy -= 1
        yy -= 0.4
    ax.axvline(1, color=TEXT, lw=0.7, ls="--")
    ax.text(1.03, 0, "Rate ratio (95% CrI)", transform=right, va="center", fontsize=6.6, weight="bold")
    ax.set_yticks(ticks, labels, fontsize=6.8); ax.set_ylim(min(ticks) - 0.7, 0.6)
    xt = [0.75, 1, 1.5, 2]
    ax.set_xscale("log"); ax.minorticks_off(); ax.set_xticks(xt, [f"{t:g}" for t in xt]); ax.set_xlim(*xlim)
    ax.grid(axis="y", visible=False); ax.set_xlabel("Rate ratio, INLA (log scale)", fontsize=7.5)


MOVES = {"cases_early": "Own cases,\n2–104 weeks before", "cases_last": "Own cases,\nlast week", "loc": "Locality effect", "state": "State effect",
         "neighbours": "Cases within 10 km", "forest": "Forest and\ndeforestation", "population": "Population", "access": "Roads and\nprotected areas",
         "temp": "Temperature", "precip": "Rainfall", "mining": "Mining"}
PALE = "#f9b896"


def moves(ax, file=ROOT / "results/weekly/dl/train2023_mining_nb10_4wk/explain_weekly.json", labels=MOVES):
    """Transformer: factor by which a locality's own value of each input changes its expected cases, against a typical locality's value
    (dl/weekly/explain_weekly.py). Dot: median; thick: middle 50%; thin: 5th to 95th percentile."""
    s = open(file).read(); d = json.loads(s[s.index("{"):].strip().rstrip(";")); q = d["summary"]; assert "neighbours" in q["all"], "not the model of the paper"
    order = sorted(labels, key=lambda g: -q["top5"][g]["mean_abs"]); print(d["n"], {g: (q["all"][g]["mean_abs"], q["top5"][g]["mean_abs"]) for g in order})
    for i, g in enumerate(order):
        for sub, c, dy in (("all", PALE, 0.19), ("top5", ORANGE, -0.19)):
            a = q[sub][g]["q"]; y = -i + dy
            ax.plot([a[0], a[4]], [y, y], color=c, lw=1.1); ax.plot([a[1], a[3]], [y, y], color=c, lw=3.8, solid_capstyle="butt")
            ax.plot(a[2], y, "o", color=c, mec="black", mew=0.5, ms=4, zorder=4)
    ax.axvline(1, color=TEXT, lw=0.7, ls="--", zorder=0); ax.set_xscale("log"); ax.minorticks_off(); ax.set_xlim(1 / 21, 72)
    ax.set_xticks([1 / 16, 1 / 4, 1, 4, 16, 64], ["÷16", "÷4", "1", "×4", "×16", "×64"])
    ax.set_yticks(-np.arange(len(order)), [labels[g] for g in order], fontsize=6.8); ax.set_ylim(-len(order) + 0.45, 0.55); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Change in expected cases,\ntransformer (log scale)", fontsize=7.5)
    ax.legend([Line2D([], [], color=c, lw=3.8, marker="o", mec="black", mew=0.5, ms=4) for c in (PALE, ORANGE)], ["All localities", "Top-ranked 5%"], loc="lower center",
              bbox_to_anchor=(0.32, 1.0), ncol=2, frameon=False, fontsize=8.4, handlelength=1.5, columnspacing=1.1, handletextpad=0.5, borderaxespad=0.2)


def importance(ax, step=""):
    """step: "" weekly, "monthly_" monthly."""
    f = pd.concat([pd.read_csv(OUT / f"permutation_{step}{m}.csv") for m in ("inla", "transformer")])
    base = f[f.group == "none"].set_index("model").top5
    f = f[f.group != "none"].copy()
    f["fall"] = 100 * (f.model.map(base) - f.top5)
    g = f.groupby(["group", "model"]).fall.agg(["mean", "min", "max"]).unstack()
    order = g["mean"].max(axis=1).sort_values(ascending=False).index
    print("Top 5% unshuffled:", base.round(4).to_dict(), "\n", g.loc[order].round(2).to_string())
    for j, m in enumerate(("INLA", "Transformer")):
        y = -np.arange(len(order)) + (0.19 if j == 0 else -0.19)
        v = g.loc[order]
        ax.barh(y, v["mean"][m], height=0.36, color=COL[m])
        for yy, a, b in zip(y, v["mean"][m], v["max"][m]):
            ax.text(max(b, 0) + 0.7, yy, f"{abs(a) if abs(a) < 0.05 else a:.1f}", va="center", fontsize=6.6)
    ax.set_yticks(-np.arange(len(order)), [LABEL.get(o, o) for o in order], fontsize=6.8)
    ax.set_ylim(-len(order) + 0.45, 0.55); ax.set_xlim(min(0, g["min"].min().min()), g["max"].max().max() * 1.16)
    ax.grid(axis="y", visible=False); ax.set_xlabel("Fall in cases reached (% points)", fontsize=7.5)


def main():
    fig = plt.figure(figsize=(W * MM, H * MM))
    box = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])  # noqa: E731
    moves(box(34, 75, 41, 78)); effects(box(125, 75, 46, 78))
    total(box(17, 12, 179, 45), "weekly")
    for a, x, y in (("A", 1, 154), ("B", 79, 154), ("C", 1, 58)):
        letter(fig, a, x, y)
    key(fig, 0.5, 162.5 / H, fs=9.6)                                      # 11.5 pt after enlarge()
    for line in fig.legends[0].get_lines():
        line.set_linewidth(2.4)
    enlarge(fig)
    save(fig, "Figs/Main", "Figure2")


if __name__ == "__main__":
    main()
