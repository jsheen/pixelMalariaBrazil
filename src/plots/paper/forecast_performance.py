"""Not a paper figure as a whole: Figure 2 of an earlier draft. pr_panels() draws panels A and B of figureS10.py; the other panels are kept
here in case they are needed (writes results/paper/forecast_performance.png).
The two weekly models (INLA zinb2 + neighbours, transformer + neighbours) on the 2024 hold-out.
Panels b-d as src/plots/weekly/weekly_auc_pr_plot.py (its functions are reused). Panels e, f: share of cases in the top
X% of localities each week, with 95% intervals from resampling municipalities, as dl/bootstrap_compare.py (same
algorithm; not imported because it needs PyTorch).   python src/plots/paper/forecast_performance.py [reps, default 1000]
Tables: results/paper/forecast_capture.csv (reused if there with the same reps; delete to recompute), forecast_accuracy.csv
"""
from common import *  # noqa: F401,F403
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve
import weekly_auc_pr_plot as W

INLA, DL, LAST = "INLA", "Transformer", "Last week's cases"
COL = {INLA: BLUE, DL: ORANGE, LAST: GREY, "Logistic baseline": GREY}
SRC = dict(zip((INLA, DL), W.MODELS.values()))
KEY = ["unique_id", "year", "week"]
BUDGETS = np.array([0.0025, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 0.50])


def captured(w, cases, order, nt, nl):
    """dl/bootstrap_compare.py's captured(): weighted cases in the top ceil(budget * N) locality copies each week."""
    wp, cp = w[order].reshape(nt, nl), cases[order].reshape(nt, nl)
    cw, cc = np.cumsum(wp, 1), np.cumsum(wp * cp, 1)
    k = np.ceil(BUDGETS * cw[0, -1])
    out = np.zeros(len(BUDGETS))
    for m in range(nt):
        i = np.searchsorted(cw[m], k, side="right")
        full_w = np.where(i > 0, cw[m, np.maximum(i - 1, 0)], 0.0)
        full_c = np.where(i > 0, cc[m, np.maximum(i - 1, 0)], 0.0)
        out += full_c + np.where(i < nl, (k - full_w) * cp[m, np.minimum(i, nl - 1)], 0.0)
    return out


def boot(d, cases, rules, reps, setting):
    sizes = d.groupby(["year", "week"]).size()
    assert sizes.nunique() == 1
    nt, nl = len(sizes), int(sizes.iloc[0])
    rng = np.random.default_rng(324)
    codes, mun = np.unique(d.unique_id.str.split("_").str[0].to_numpy(), return_inverse=True)
    wk, tie = np.repeat(np.arange(nt), nl), rng.random(len(d))
    orders = {r: np.lexsort((-tie, -s, wk)) for r, s in rules.items()}
    share = lambda w: np.stack([captured(w, cases, o, nt, nl) / (w * cases).sum() for o in orders.values()])  # noqa: E731
    est = share(np.ones(len(d)))
    B = np.stack([share(rng.multinomial(len(codes), np.full(len(codes), 1 / len(codes))).astype(float)[mun]) for _ in range(reps)])
    lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
    names = list(rules)
    rows = [dict(setting=setting, rule=r, budget=b, estimate=est[i, j], lo95=lo[i, j], hi95=hi[i, j])
            for i, r in enumerate(names) for j, b in enumerate(BUDGETS)]
    for q in (INLA, LAST):
        D = B[:, 1] - B[:, names.index(q)]                                # rules are ordered INLA, transformer, last week
        l2, h2 = np.percentile(D, [2.5, 97.5], axis=0)
        rows += [dict(setting=setting, rule=f"{DL} - {q}", budget=b, estimate=est[1, j] - est[names.index(q), j], lo95=l2[j],
                      hi95=h2[j]) for j, b in enumerate(BUDGETS)]
    print(f"{setting}: {nl:,} localities, {nt} weeks, {len(codes)} municipalities, {cases.sum():,.0f} cases", flush=True)
    return pd.DataFrame(rows).assign(reps=reps, localities=nl)


def capture(reps):
    f = OUT / "forecast_capture.csv"
    if f.exists() and (pd.read_csv(f).reps == reps).all():
        return pd.read_csv(f)
    rd = lambda p: pd.read_csv(Path(p).expanduser(), dtype={"unique_id": str})  # noqa: E731
    d = rd(SRC[INLA])[KEY + ["cases", "expected"]].merge(rd(SRC[DL])[KEY + ["cases", "cases_lag1", "expected"]], on=KEY, suffixes=("", "_dl"))
    assert (d.cases == d.cases_dl).all()
    d = d.sort_values(["year", "week", "unique_id"], ignore_index=True)
    a = boot(d, d.cases.to_numpy(float), {INLA: d.expected.to_numpy(), DL: d.expected_dl.to_numpy(), LAST: d.cases_lag1.to_numpy(float)},
             reps, "final data")
    rt = rd("~/pixelMalariaBrazil_secrets/realtime_weekly/inla_realtime_2024_zinb2_nb.csv.gz").merge(
        rd(Path(SRC[DL]).parents[1] / "realtime_2024/All_predictions.csv.gz")[KEY + ["expected_nc"]], on=KEY)
    rt = rt.sort_values(["year", "week", "unique_id"], ignore_index=True)
    # zinb2's expected count rises with mu, so ranking by mu is the same as ranking by E[Y]
    b = boot(rt, rt.window_cases.to_numpy(float), {INLA: (rt.eta_final + rt.d_other + rt.d_nc).to_numpy(), DL: rt.expected_nc.to_numpy(),
                                                   LAST: rt.lag_rep.to_numpy(float)}, reps, "real time")
    res = pd.concat([a, b])
    res.to_csv(f, index=False, float_format="%.5g")
    return res


def weekly_2024():
    data = {m: W.load(p) for m, p in SRC.items()}
    common = sorted(set.intersection(*[set(d.index) for d in data.values()]))
    return {m: d.loc[common] for m, d in data.items()}, common


# direct labels of the precision-recall curves: recall of the marked point, then the label's place (x, y) and alignment
PLACE = {"all": {DL: (0.27, 0.35, 0.92, "left"), "Logistic baseline": (0.76, 0.76, 0.75, "center"), INLA: (0.86, 0.68, 0.17, "right"), LAST: (0.62, 0.59, 0.30, "right")},
         "new": {DL: (0.10, 0.20, 0.52, "left"), "Logistic baseline": (0.28, 0.36, 0.40, "left"), INLA: (0.50, 0.54, 0.28, "left")}}


def label_curves(ax, which, curves, random):
    """Shade the transformer's gain over the logistic baseline and label each curve on the plot."""
    g = np.linspace(0.005, 1, 400)
    at = {m: np.interp(g, r[::-1], p[::-1]) for m, (r, p, _) in curves.items()}   # recall falls along the curve
    ax.fill_between(g, at["Logistic baseline"], at[DL], where=at[DL] > at["Logistic baseline"], color=COL[DL], alpha=0.18, lw=0, zorder=1)
    for m, (x0, x, y, ha) in PLACE[which].items():
        c = {GREY: "#555555"}.get(COL[m], COL[m]); y0 = np.interp(x0, g, at[m])
        end = (x, y - 0.045) if ha == "center" else (x + (-0.012 if ha == "left" else 0.012), y)      # centered: the label sits above its point
        ax.plot([x0, end[0]], [y0, end[1]], color=c, lw=0.6, zorder=4)
        ax.plot(x0, y0, "o", ms=2.6, color=c, zorder=5)
        ax.text(x, y, f"{m} ({curves[m][2]:.2f})", color=c, fontsize=6.8, ha=ha, va="center")
    if random > 0.03:                                                    # otherwise no room: named in the caption
        ax.text(0.03, random + 0.012, f"Random ({random:.2f})", color=TEXT, fontsize=6.8, va="bottom")


def pr_panels(axes, data, common, fs=None):
    """Precision-recall curves over all locality-weeks (left) and new outbreaks (right)."""
    bases, acc = W.baseline(common), []
    for ax, which, head in zip(axes, ("all", "new"), ("All locality-weeks", "New outbreaks")):
        c = data[INLA]["cases"].to_numpy()
        keep = W.new_outbreak_mask(data[INLA]["cases"]) if which == "new" else ~np.isnan(c)
        y = (c[keep] > 0).astype(int)
        sc = {m: d["expected"].to_numpy()[keep] for m, d in data.items()}
        for nm, b in bases[which].items():
            sc["Logistic baseline" if nm.startswith("log") else LAST] = b.reindex(columns=data[INLA]["cases"].columns).to_numpy()[keep]
        curves = {}
        for m, s in sc.items():
            p, r, _ = precision_recall_curve(y, s)
            ap = average_precision_score(y, s); curves[m] = (r, p, ap)
            i = r >= 0.005                                             # the first few flags are too few to plot
            ax.plot(r[i], p[i], {"Logistic baseline": "--", LAST: "-."}.get(m, "-"), color=COL[m], lw=1 if COL[m] == GREY else 1.4,
                    label=f"{m} (AP {ap:.2f})", rasterized=True)
            acc.append(dict(model=m, set=which, measure="average precision", value=ap))
        ax.axhline(y.mean(), color=TEXT, ls=":", lw=0.8, label=f"Random ({y.mean():.2f})")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel("Recall", fontsize=fs); ax.set_ylabel("Precision", fontsize=fs)
        if fs:
            ax.text(0, 1.03, head, transform=ax.transAxes, fontsize=7.5, va="bottom", color="#555")
            label_curves(ax, which, curves, y.mean())
        else:
            ax.legend(loc="upper right")
        print(which, f"{keep.sum():,} locality-weeks, {y.sum():,} with cases")
    return acc


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    cap = capture(reps)
    data, common = weekly_2024()
    fig, AX = plt.subplots(3, 2, figsize=(180 * MM, 195 * MM), layout="constrained")
    acc = []

    ax = AX[0, 0]
    obs = data[INLA]["cases"].sum()
    ax.plot(obs.index, obs, color=TEXT, lw=1.4, label="Observed")
    for m, d in data.items():
        e = d["expected"].sum()
        ax.plot(e.index, e, color=COL[m], lw=1.4, label=m)
        acc.append(dict(model=m, set="total", measure="predicted / observed", value=e.sum() / obs.sum()))
    ax.set_ylim(0); ax.set_xlim(1, 52); ax.set_xlabel("Epidemiological week, 2024"); ax.set_ylabel("Cases per week")
    ax.legend(loc="lower left", ncol=3)
    title(ax, "a", "Total cases, observed and predicted")

    ax = AX[0, 1]
    a = pd.read_csv(ROOT / "results/weekly/auc_2024.csv")
    for m, old in zip((INLA, DL), W.MODELS):
        for meas, ls, lab in (("all", "-", "all"), (f"new-outbreak {W.LOOKBACK}wk", "--", "new outbreaks")):
            s = a[(a.model == old) & (a.measure == meas)]
            ax.plot(s.week, s.auc, ls, color=COL[m], lw=1.3, label=f"{m}, {lab}")
            acc.append(dict(model=m, set=lab, measure="mean weekly AUC", value=s.auc.mean()))
    ax.set_xlim(1, 52); ax.set_ylim(0.75, 1); ax.set_xlabel("Epidemiological week, 2024"); ax.set_ylabel("AUC (axis starts at 0.75)")
    ax.legend(loc="lower left", ncol=2)
    title(ax, "b", "Telling localities with cases from those without")

    acc += pr_panels(AX[1], data, common)
    title(AX[1, 0], "c", "Precision and recall, all locality-weeks"); title(AX[1, 1], "d", "Precision and recall, new outbreaks")

    for ax, setting, let, txt in ((AX[2, 0], "final data", "e", "Cases reached, using final case counts"),
                                  (AX[2, 1], "real time", "f", "Cases reached, using data available at the time")):
        for m in (INLA, DL, LAST):
            s = cap[(cap.setting == setting) & (cap.rule == m)]
            ax.fill_between(100 * s.budget, 100 * s.lo95, 100 * s.hi95, color=COL[m], alpha=0.15, lw=0)
            ax.plot(100 * s.budget, 100 * s.estimate, "-o", ms=2.2, lw=1.3, color=COL[m], label=m)
        ax.set_xscale("log"); ax.set_xticks([0.25, 0.5, 1, 2, 5, 10, 20, 50], ["0.25", "0.5", "1", "2", "5", "10", "20", "50"])
        ax.minorticks_off(); ax.set_ylim(0, 100); ax.set_xlabel("Localities visited each week (%, log scale)")
        ax.set_ylabel("Share of cases reached (%)"); ax.legend(loc="upper left")
        title(ax, let, txt)
    pd.DataFrame(acc).to_csv(OUT / "forecast_accuracy.csv", index=False, float_format="%.4g")
    print(pd.DataFrame(acc).to_string(index=False))
    print(cap[cap.budget.isin([0.01, 0.05, 0.1])].to_string(index=False))
    fig.savefig(OUT / "forecast_performance.png", dpi=300)


if __name__ == "__main__":
    main()
