"""Figure S10: precision-recall curves, ROC curves, weekly AUC and calibration of the weekly models, 2024 hold-out (final case counts as inputs).
Run tables_information.py first (G, H).
    python3 src/plots/paper/figureS10.py
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

import forecast_performance as P
from common import *  # noqa: F401,F403

data, common = P.weekly_2024(); bases = P.W.baseline(common)
C = data[P.INLA]["cases"]; c = C.to_numpy(); new = P.W.new_outbreak_mask(C)
STY = {P.DL: (ORANGE, "-", 1.7), P.INLA: (BLUE, "-", 1.7), "Logistic baseline": ("#6b6b6b", "--", 1.3), P.LAST: ("#6b6b6b", "-.", 1.2)}
FS, W, H = 8.4, 180, 222
fig = plt.figure(figsize=(W * MM, H * MM))
box = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])  # noqa: E731
top, low = (box(15, 114, 66, 45), box(110, 114, 66, 45)), (box(15, 70, 66, 28), box(110, 70, 66, 28))
pr, cal = (box(15, 174, 66, 41), box(110, 174, 66, 41)), (box(15, 11, 66, 43), box(110, 11, 66, 43))
P.pr_panels(pr, data, common, fs=FS)
for ax in pr:
    for t in ax.texts[1:]:
        t.set_fontsize(7.6)
    ax.texts[0].set_fontsize(FS)                                         # heading, as in the other panels
for ax, bx, which, head in zip(top, low, ("all", "new"), ("All locality-weeks", "New outbreaks")):
    keep = new if which == "new" else ~np.isnan(c)
    sc = {m: d["expected"].to_numpy() for m, d in data.items()}
    for nm, b in bases[which].items():
        sc["Logistic baseline" if nm.startswith("log") else P.LAST] = b.reindex(columns=C.columns).to_numpy()
    for m in [m for m in STY if m in sc]:
        s, (col, ls, lw) = sc[m], STY[m]
        f, t, _ = roc_curve(c[keep] > 0, s[keep]); a = roc_auc_score(c[keep] > 0, s[keep])
        ax.plot(f, t, color=col, ls=ls, lw=lw, label=f"{m} ({a:.2f})" if m == P.LAST else f"{m} ({a:.3f})", rasterized=True)
        wk = [j for j in range(52) if keep[:, j].any()]
        auc = [roc_auc_score(c[keep[:, j], j] > 0, s[keep[:, j], j]) for j in wk]
        print(which, m, f"pooled {a:.3f}, weekly mean {np.mean(auc):.3f} ({min(auc):.3f}-{max(auc):.3f})")
        if m != P.LAST:
            bx.plot(np.array(wk) + 1, auc, color=col, ls=ls, lw=lw)
    ax.plot([0, 1], [0, 1], ":", color=TEXT, lw=0.8); ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
    ax.set_xlabel("False positive rate", fontsize=FS); ax.set_ylabel("Recall", fontsize=FS)
    ax.legend(loc="lower right", fontsize=7.8, frameon=False, title="AUC in brackets", title_fontsize=7.8, alignment="left", labelspacing=0.25, borderaxespad=0.2)
    ax.text(0, 1.03, head, transform=ax.transAxes, fontsize=FS, color="#555", va="bottom")
    bx.set_xlim(1, 52); bx.set_xticks([1, 13, 26, 39, 52]); bx.set_ylim(*((0.9, 0.97) if which == "all" else (0.8, 0.95)))
    bx.set_xlabel("Week of 2024", fontsize=FS); bx.set_ylabel("AUC each week", fontsize=FS)
R = pd.read_csv(OUT / "calibration.csv")                                 # G, H: predicted probability of any case and how often there was one
for ax, which, hi, head in zip(cal, ("all", "new"), (1, 0.5), ("All locality-weeks", "New outbreaks")):
    ax.plot([0, hi], [0, hi], ":", color=TEXT, lw=0.9)
    for m in ("Logistic baseline", P.INLA, P.DL):
        q, (col, ls, lw) = R[(R.set == which) & (R.model == m)], STY[m]
        ax.vlines(q.predicted, q.obs_lo, q.obs_hi, color=col, lw=1, alpha=0.7); ax.plot(q.predicted, q.observed, color=col, ls=ls, lw=lw, marker="o", ms=3.2, label=m)
    ax.set_xlim(0, hi); ax.set_ylim(0, hi); ax.set_xticks(ax.get_yticks()); ax.set_xlim(0, hi); ax.set_xlabel("Predicted chance of any case", fontsize=FS); ax.set_ylabel("Share with cases", fontsize=FS)
    ax.legend(*(v[::-1] for v in ax.get_legend_handles_labels()), loc="upper left", fontsize=7.8, frameon=False, labelspacing=0.3, borderaxespad=0.2)
    ax.text(0, 1.03, head, transform=ax.transAxes, fontsize=FS, color="#555", va="bottom")
for ax in (*pr, *top, *low, *cal):
    ax.tick_params(labelsize=FS - 0.6); ax.grid(color="#e3e3e3", lw=0.6)
for a, x, y in (("A", 1, 216), ("B", 96, 216), ("C", 1, 160), ("D", 96, 160), ("E", 1, 99), ("F", 96, 99), ("G", 1, 55), ("H", 96, 55)):
    fig.text(x / W, y / H, a, fontsize=14, weight="bold", va="bottom")
save(fig, "Figs/Supplementary", "FigureS10")
