# =================================================================
# Locality-week accuracy of the two weekly nb models, 2024 hold-out:
# one figure, three panels.
#   (a) AUC by week, from results/weekly/auc_2024.csv (weekly_auc.py):
#       "all" (solid) and "new outbreak, 4 quiet weeks" (dashed).
#   (b) precision-recall over all locality-weeks of 2024, pooled;
#       label = >= 1 case, score = predicted expected count.
#   (c) the same over new-outbreak locality-weeks only (zero cases
#       in the preceding 4 weeks).
# Average precision (AP) is in each legend; the gray dotted line is
# the positive rate (what a random ranking scores). Both models are
# scored on the localities they share, as in weekly_auc.py.
# Writes results/weekly/auc_pr_2024.png and auc_pr_2024_summary.csv.
#   python src/plots/weekly/weekly_auc_pr_plot.py   (run weekly_auc.py first)
# =================================================================
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve  # noqa: E402

RES = os.environ.get("RES_ROOT", "results")
MODELS = {
    "INLA zinb2+nb": f"{RES}/weekly/holdout_2km/train2023_fixrho_zinb2_nb10_4wk/holdout_2024/All_predictions.csv.gz",
    "transformer+nb": f"{RES}/weekly/dl/train2023_mining_nb10_4wk/holdout_2024/All_predictions.csv.gz",
}
COLOR = {"INLA zinb2+nb": "#257de0", "transformer+nb": "#f47230"}   # categorical slots 1, 2
LOOKBACK = 4
OUT = f"{RES}/weekly/auc_pr_2024.png"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"


def load(path):
    d = pd.read_csv(path, usecols=["unique_id", "week", "expected", "cases"])
    return d.pivot(index="unique_id", columns="week")


def new_outbreak_mask(cases):
    """True where the locality had 0 cases in each of the previous LOOKBACK weeks (all observed)."""
    c = cases.to_numpy()
    m = np.zeros_like(c, dtype=bool)
    for j in range(LOOKBACK, c.shape[1]):
        prior = c[:, j - LOOKBACK:j]
        m[:, j] = (~np.isnan(prior)).all(1) & (np.nan_to_num(prior) == 0).all(1) & ~np.isnan(c[:, j])
    return m


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=9.5, color=TEXT)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def main():
    data = {m: load(p) for m, p in MODELS.items()}
    common = sorted(set.intersection(*[set(d.index) for d in data.values()]))
    data = {m: d.loc[common] for m, d in data.items()}

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    a = pd.read_csv(f"{RES}/weekly/auc_2024.csv")
    ax = axes[0]
    for m in MODELS:
        for meas, ls in (("all", "-"), (f"new-outbreak {LOOKBACK}wk", "--")):
            s = a[(a.model == m) & (a.measure == meas)]
            ax.plot(s.week, s.auc, ls, color=COLOR[m], lw=2,
                    label=f"{m}{'' if meas == 'all' else ', new'}")
    ax.set_ylim(0.75, 1.0)
    ax.set_xlabel("epidemiological week, 2024", color=TEXT2, fontsize=9)
    ax.set_ylabel("AUC", color=TEXT2, fontsize=9)
    ax.legend(fontsize=7.5, frameon=False, loc="lower left", ncol=2, columnspacing=1)
    style(ax, "(a) AUC by week\nsolid: all localities; dashed: new outbreaks")

    rows = []
    for ax, which in ((axes[1], "all"), (axes[2], "new")):
        for m, d in data.items():
            e, c = d["expected"].to_numpy(), d["cases"].to_numpy()
            keep = new_outbreak_mask(d["cases"]) if which == "new" else ~np.isnan(c)
            y, s = (c[keep] > 0).astype(int), e[keep]
            p, r, _ = precision_recall_curve(y, s)
            ap = average_precision_score(y, s)
            ax.plot(r, p, color=COLOR[m], lw=2, label=f"{m}  AP {ap:.3f}")
            rows.append({"model": m, "set": which, "locality_weeks": int(keep.sum()),
                         "positives": int(y.sum()), "positive_rate": y.mean(), "average_precision": ap})
        ax.axhline(y.mean(), color=TEXT2, ls=":", lw=1)
        ax.text(0.01, y.mean() + 0.01, f"random ranking {y.mean():.3f}", ha="left", va="bottom", fontsize=7.5, color=TEXT2)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("recall", color=TEXT2, fontsize=9)
        ax.set_ylabel("precision", color=TEXT2, fontsize=9)
        ax.legend(fontsize=8, frameon=False, loc="upper right")
        n, k = int(keep.sum()), int(y.sum())
        style(ax, (f"(b) precision-recall, all locality-weeks" if which == "all" else
                   f"(c) precision-recall, new outbreaks ({LOOKBACK} wk quiet)")
              + f"\n{n:,} locality-weeks, {k:,} with cases")

    fig.suptitle(f"Weekly models with neighbours: locality-week accuracy, 2024 hold-out ({len(common):,} shared localities)",
                 x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(OUT, dpi=160)
    pd.DataFrame(rows).to_csv(OUT.replace(".png", "_summary.csv"), index=False, float_format="%.6g")
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
