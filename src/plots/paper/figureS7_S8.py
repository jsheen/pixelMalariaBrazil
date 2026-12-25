"""Figures S7 (monthly) and S8 (weekly): observed and predicted cases per state, in sample running on into 2024, with 95% bounds.
    python3 src/plots/paper/figureS7_S8.py
Bounds: see fits.py. All states share one scale per figure: log(1 + cases), so that 0 can be shown.
"""
from fits import WIDE, draw, key, series
from common import *  # noqa: F401,F403
import numpy as np
import pandas as pd

W, H, STEP = 180, 186, 43.5
YT = [0, 10, 100, 1000, 10000]
cover = []
for step, name, ymax in (("monthly", "FigureS7", 50000), ("weekly", "FigureS8", 12000)):
    r = series(step)
    order = r["INLA"][r["INLA"].state != "All states"].groupby("state")["observed"].sum().sort_values(ascending=False)
    print(step, "no cases, not drawn:", order.index[order == 0].tolist())
    order = order.index[order > 0]; assert len(order) == 8
    fig = plt.figure(figsize=(W * MM, H * MM))
    for i, st in enumerate(order):                                        # by row: most cases first
        row, col = divmod(i, 2)
        ax = fig.add_axes([(17 + 88 * col) / W, (H - 12 - STEP * row - 34) / H, 73 / W, 34 / H])
        top, cv = draw(ax, r, st, step, lw=0.7); cover += cv
        assert top <= ymax, (step, st, top)
        ax.set_yscale("function", functions=(np.log1p, np.expm1)); ax.set_ylim(0, ymax)
        ax.set_yticks(YT, [f"{v:,}" for v in YT]); ax.minorticks_off()
        ax.tick_params(labelbottom=row == 3, labelleft=col == 0)
        tr = ax.get_xaxis_transform()
        ax.text(0, 1.03, st, transform=ax.transAxes, va="bottom", fontsize=8.5, weight="bold")
        if row == 0:
            ax.text(2023.6, 1.03, "In sample", transform=tr, fontsize=7.2, ha="right", va="bottom", color="#555")
            ax.text(2024.4, 1.03, "Out of sample", transform=tr, fontsize=7.2, va="bottom", color="#555")
        if row == 3:
            for x, t in ((2014.5, "Year"), (2024 + WIDE / 2, f"{'Month' if step == 'monthly' else 'Week'} of 2024")):
                ax.text(x, -0.15, t, transform=tr, ha="center", va="top", fontsize=7.5)
    fig.text(0.012, 0.52, f"{step.capitalize()} cases (log scale)", rotation=90, va="center", ha="center", fontsize=8.5)
    key(fig, 0.52, 1 - 3.2 / H)
    save(fig, "Figs/Supplementary", name)
c = pd.DataFrame(cover, columns=["step", "model", "years", "state", "inside", "n"])
t = c.groupby(["step", "model", "years"])[["inside", "n"]].sum(); print((100 * t.inside / t.n).round(1).to_string())
c = c[c.years == "2024"].assign(pct=lambda q: (100 * q.inside / q.n).round()); print(c.pivot(index="state", columns=["step", "model"], values="pct").to_string())
