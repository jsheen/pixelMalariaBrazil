"""Figure S6: permutation importance of the inputs in both models, weekly (A) and monthly (B).
Run permutation_importance.py and permutation_monthly.py first.   python3 src/plots/paper/figureS6.py
"""
from figure2 import enlarge, importance
from fits import COL
from common import *  # noqa: F401,F403

W, H = 180, 88
fig = plt.figure(figsize=(W * MM, H * MM))
for a, x, step, name in (("A", 31, "", "Weekly models"), ("B", 122, "monthly_", "Monthly models")):
    ax = fig.add_axes([x / W, 13 / H, 55 / W, 60 / H]); importance(ax, step); ax.set_title(name, fontsize=9, loc="left", color="#555", pad=3)
    fig.text((x - 30) / W, 74 / H, a, fontsize=14, weight="bold", va="bottom", ha="left")
fig.legend([plt.Rectangle((0, 0), 1, 1, color=COL[m]) for m in ("INLA", "Transformer")], ["INLA", "Transformer"], loc="center", bbox_to_anchor=(0.5, 84.5 / H),
           ncol=2, frameon=False, fontsize=8.8, handlelength=1.6, columnspacing=2)
enlarge(fig)
save(fig, "Figs/Supplementary", "FigureS6")
