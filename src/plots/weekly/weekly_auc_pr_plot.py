# =================================================================
# Locality-week accuracy of the two weekly nb models, 2024 hold-out:
# one figure, three panels.
#   (a) AUC by week, from results/weekly/auc_2024.csv (weekly_auc.py):
#       "all" (solid) and "new outbreak, 4 quiet weeks" (dashed).
#   (b) precision-recall over all locality-weeks of 2024, pooled;
#       label = >= 1 case, score = predicted expected count.
#   (c) the same over new-outbreak locality-weeks only (zero cases
#       in the preceding 4 weeks).
# Panels (b)-(e) also show simple baselines in gray. "Logistic baseline"
# (dashed): a logistic regression on two inputs, fit to 2023's locality-weeks
# of the panel's set (all, or new-outbreak only) and scored on 2024's: log(1 + own cases in the previous 52 weeks) and nb10_log_lag1
# (log(1 + cases within 10 km in the previous 4 weeks)). Final counts, as in
# the models' hold-out predictions. "Last week's cases" (dash-dot, panels b
# and d only; it is 0 for every new-outbreak row): rank by the locality's
# cases in week t-1.
# Average precision (AP) is in each legend; the gray dotted line is
# the positive rate (what a random ranking scores). Both models are
# scored on the localities they share, as in weekly_auc.py.
# Second row: (d), (e) ROC curves (recall against false positive rate) for
# the sets of (b), (c), with the dashed random diagonal; the lower-left
# block lists N flagged and the false positive rate at 50/80/90/100% recall.
# Writes results/weekly/auc_pr_2024.pdf and auc_pr_2024_summary.csv.
#   python src/plots/weekly/weekly_auc_pr_plot.py   (run weekly_auc.py first)
# =================================================================
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve  # noqa: E402

RES = os.environ.get("RES_ROOT", "results")
MODELS = {
    "INLA zinb2+nb": f"{RES}/weekly/holdout_2km/train2023_fixrho_zinb2_nb10_4wk/holdout_2024/All_predictions.csv.gz",
    "transformer+nb": f"{RES}/weekly/dl/train2023_mining_nb10_4wk/holdout_2024/All_predictions.csv.gz",
}
COLOR = {"INLA zinb2+nb": "#257de0", "transformer+nb": "#f47230"}   # categorical slots 1, 2
LOOKBACK = 4
SEC = os.path.expanduser("~/pixelMalariaBrazil_secrets/twokm_weekly")
OUT = f"{RES}/weekly/auc_pr_2024.pdf"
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


RECALLS = (0.5, 0.8, 0.9, 1.0)


def tp_at(y, s, n):
    """Positives among the n top-scored (n always ends on a whole tie block, as n_at_recall returns it)."""
    return int(y[s >= np.sort(s)[::-1][n - 1]].sum())


def n_at_recall(y, s, rec):
    """Locality-weeks flagged when recall first reaches rec (ties at the cutoff score flagged together)."""
    o = np.argsort(-s, kind="stable")
    tp = np.cumsum(y[o])
    i = np.searchsorted(tp, np.ceil(rec * y.sum() - 1e-9))
    return int((s >= s[o][i]).sum())


def full_recall_n(y, s):
    """Locality-weeks flagged when recall first reaches 1: all with score >= the lowest-scored positive (ties flagged together)."""
    return int((s >= s[y == 1].min()).sum())


BASE_STYLE = {"logistic baseline": "--", "last week's cases": "-."}


def baseline(common):
    """Baseline scores for 2024: {set: {name: DataFrame unique_id x week}}, set "all" or "new"."""
    from sklearn.linear_model import LogisticRegression
    m = pd.read_csv(f"{SEC}/merged.csv.gz", usecols=["unique_id", "year", "week", "cases"], dtype={"unique_id": str})
    m = m[m.year.between(2022, 2024) & m.unique_id.isin(common)]
    nb = pd.read_csv(f"{SEC}/neighbour_features_10km_4wk.csv.gz", usecols=["unique_id", "year", "week", "nb10_log_lag1"],
                     dtype={"unique_id": str})
    nb = nb[nb.year.between(2023, 2024) & nb.unique_id.isin(common)]
    C = m.pivot_table(index="unique_id", columns=["year", "week"], values="cases", aggfunc="sum")
    C = C.reindex(common).sort_index(axis=1)
    c = np.nan_to_num(C.to_numpy())
    cs = np.concatenate([np.zeros((len(c), 1)), np.cumsum(c, 1)], 1)
    j = np.arange(c.shape[1])
    own52 = cs[:, j] - cs[:, np.maximum(j - 52, 0)]          # cases in weeks t-52 .. t-1
    quiet = np.zeros_like(c, bool)
    for k in range(LOOKBACK, c.shape[1]):
        quiet[:, k] = (c[:, k - LOOKBACK:k] == 0).all(1)
    N = nb.pivot_table(index="unique_id", columns=["year", "week"], values="nb10_log_lag1").reindex(common)
    N = N.reindex(columns=C.columns).to_numpy()
    yrs = np.array([y for y, _ in C.columns])
    X = np.stack([np.log1p(own52), np.nan_to_num(N)], -1)
    te = yrs == 2024
    weeks = [w for y, w in C.columns if y == 2024]
    frame = lambda a: pd.DataFrame(a, index=common, columns=weeks)  # noqa: E731
    out = {}
    for which, rows in (("all", np.ones_like(quiet)), ("new", quiet)):
        tr = rows & (yrs == 2023)[None, :] & ~np.isnan(N)
        lr = LogisticRegression().fit(X[tr], (c[tr] > 0).astype(int))
        print(f"logistic baseline ({which}) coefficients (own52, nb10): {lr.coef_[0]}")
        out[which] = {"logistic baseline": frame(lr.decision_function(X[:, te].reshape(-1, 2)).reshape(len(common), te.sum()))}
    lag1 = np.concatenate([np.zeros((len(c), 1)), c[:, :-1]], 1)
    out["all"]["last week's cases"] = frame(lag1[:, te])
    return out


def draw_table(ax, notes):
    """Flags needed per recall level, as a small table: N flagged (share of all locality-weeks) over the FPR."""
    t = dict(transform=ax.transAxes, clip_on=False)
    xs = [0.47, 0.64, 0.81, 0.98]                     # right edges of the four value columns
    y, h = 1.0, 0.052
    ax.text(0, y, "Flags needed to reach each recall level", fontsize=10, color=TEXT, weight="bold", va="top", **t)
    y -= h
    ax.text(0, y, "N flagged (share of all locality-weeks), with the false positive rate below", fontsize=8, color=TEXT2, va="top", **t)
    y -= 1.4 * h
    for x, q in zip(xs, RECALLS):
        ax.text(x, y, f"recall {100 * q:.0f}%", fontsize=8.5, color=TEXT, weight="bold", ha="right", va="top", **t)
    y -= 0.75 * h
    ax.plot([0, xs[-1]], [y, y], color=GRID, lw=1, **t)
    for nt in notes:
        y -= 0.45 * h
        ax.text(0, y, nt["title"], fontsize=9, color=TEXT, weight="bold", va="top", **t)
        ax.text(xs[-1], y, nt["sub"], fontsize=7.5, color=TEXT2, ha="right", va="top", **t)
        y -= 1.15 * h
        for m, col, ns, fps in nt["rows"]:
            ax.plot([0.005, 0.035], [y - 0.017, y - 0.017], BASE_STYLE.get(m, "-"), color=col, lw=2.5, **t)
            ax.text(0.05, y, m, fontsize=8.5, color=TEXT, va="top", **t)
            for x, a, b in zip(xs, ns, fps):
                ax.text(x, y, a, fontsize=8.5, color=TEXT, ha="right", va="top", **t)
                ax.text(x, y - 0.85 * h, b, fontsize=7.5, color=TEXT2, ha="right", va="top", **t)
            y -= 1.85 * h
        y -= 0.1 * h
        ax.plot([0, xs[-1]], [y, y], color=GRID, lw=1, **t)
    y -= 0.5 * h
    ax.text(0, y, "precision = recall x P / N;  FPR = case-free flagged / all case-free", fontsize=7.5, color=TEXT2, va="top", **t)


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

    fig, AX = plt.subplots(2, 3, figsize=(20, 8.5))
    axes, roc_axes, note_ax = AX[0], {"all": AX[1, 1], "new": AX[1, 2]}, AX[1, 0]
    note_ax.axis("off")
    notes = []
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

    bases = baseline(common)
    rows = []
    for ax, which in ((axes[1], "all"), (axes[2], "new")):
        ends = []
        for m, d in data.items():
            e, c = d["expected"].to_numpy(), d["cases"].to_numpy()
            keep = new_outbreak_mask(d["cases"]) if which == "new" else ~np.isnan(c)
            y, s = (c[keep] > 0).astype(int), e[keep]
            p, r, _ = precision_recall_curve(y, s)
            ap = average_precision_score(y, s)
            ax.plot(r, p, color=COLOR[m], lw=2, label=f"{m}  AP {ap:.3f}")
            ends.append((m, COLOR[m], y, s))
            rows.append({"model": m, "set": which, "locality_weeks": int(keep.sum()),
                         "positives": int(y.sum()), "positive_rate": y.mean(), "average_precision": ap,
                         **{f"flagged_at_recall_{q:g}": n_at_recall(y, s, q) for q in RECALLS},
                         **{f"fpr_at_recall_{q:g}": (n_at_recall(y, s, q) - tp_at(y, s, n_at_recall(y, s, q))) / (len(y) - y.sum())
                            for q in RECALLS}})
        for bname, b in bases[which].items():
            sb = b.reindex(columns=d["cases"].columns).to_numpy()[keep]
            p, r, _ = precision_recall_curve(y, sb)
            ap = average_precision_score(y, sb)
            ax.plot(r, p, BASE_STYLE[bname], color=TEXT2, lw=1.5, label=f"{bname}  AP {ap:.3f}")
            ends.append((bname, TEXT2, y, sb))
            rows.append({"model": bname, "set": which, "locality_weeks": int(keep.sum()),
                         "positives": int(y.sum()), "positive_rate": y.mean(), "average_precision": ap,
                         **{f"flagged_at_recall_{q:g}": n_at_recall(y, sb, q) for q in RECALLS},
                         **{f"fpr_at_recall_{q:g}": (n_at_recall(y, sb, q) - tp_at(y, sb, n_at_recall(y, sb, q))) / (len(y) - y.sum())
                            for q in RECALLS}})
        P = int(y.sum())
        tot = int(keep.sum())
        neg = tot - P
        note = {"title": ("All locality-weeks (b, d)" if which == "all" else f"New outbreaks, {LOOKBACK} wk quiet (c, e)"),
                "sub": f"{P:,} with cases (P), {neg:,} case-free", "rows": []}
        rax = roc_axes[which]
        for m, col, yy, ss in ends:
            fpr, tpr, _ = roc_curve(yy, ss)
            rax.plot(fpr, tpr, BASE_STYLE.get(m, "-"), color=col, lw=1.5 if m in BASE_STYLE else 2,
                     label=f"{m}  AUC {roc_auc_score(yy, ss):.3f}")
            ns = [n_at_recall(yy, ss, q) for q in RECALLS]
            fps = []
            for q, n_ in zip(RECALLS, ns):
                hit = tp_at(yy, ss, n_)                  # can pass q * P when a tie block is flagged whole
                fps.append((n_ - hit) / neg)
                kw = dict(ms=5, mfc=col if q == 1 else "white", mec=col, mew=1.5, clip_on=False, zorder=5)
                ax.plot(hit / P, hit / n_, "o", **kw)
                rax.plot(fps[-1], hit / P, "o", **kw)
            note["rows"].append((m, col, [f"{n_ / 1000:,.1f}k ({100 * n_ / tot:.0f}%)" for n_ in ns],
                                 [f"FPR {100 * v:.1f}%" for v in fps]))
        notes.append(note)
        rax.plot([0, 1], [0, 1], "--", color=TEXT2, lw=1)
        rax.text(0.6, 0.55, "random ranking", ha="right", va="bottom", fontsize=7.5, color=TEXT2)
        rax.set_xlim(0, 1)
        rax.set_ylim(0, 1)
        rax.set_xlabel("false positive rate (case-free locality-weeks flagged)", color=TEXT2, fontsize=9)
        rax.set_ylabel("recall (true positive rate)", color=TEXT2, fontsize=9)
        rax.legend(fontsize=7.5, frameon=False, loc="lower right")
        style(rax, ("(d) ROC, all locality-weeks" if which == "all" else f"(e) ROC, new outbreaks ({LOOKBACK} wk quiet)")
              + "\ndots: recall 50 / 80 / 90 / 100%")
        ax.axhline(y.mean(), color=TEXT2, ls=":", lw=1)
        ax.text(0.01, y.mean() + 0.01, f"random ranking {y.mean():.3f}", ha="left", va="bottom", fontsize=7.5, color=TEXT2)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("recall", color=TEXT2, fontsize=9)
        ax.set_ylabel("precision", color=TEXT2, fontsize=9)
        ax.legend(fontsize=7.5, frameon=False, loc="upper right")
        n, k = int(keep.sum()), int(y.sum())
        style(ax, (f"(b) precision-recall, all locality-weeks" if which == "all" else
                   f"(c) precision-recall, new outbreaks ({LOOKBACK} wk quiet)")
              + f"\n{n:,} locality-weeks, {k:,} with cases")

    draw_table(note_ax, notes)
    fig.suptitle(f"Weekly models with neighbours: locality-week accuracy, 2024 hold-out ({len(common):,} shared localities)",
                 x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(OUT)
    pd.DataFrame(rows).to_csv(OUT.replace(".pdf", "_summary.csv"), index=False, float_format="%.6g")
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
