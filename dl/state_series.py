"""State-level time series of the transformer's predictions, in sample (training years) and out of sample (test year).

    python dl/state_series.py [--run results/dl/train2023_mining] [--panel PANEL.npz] [--device cpu]   # needs torch
    python dl/state_series.py --plot-only                                   # intervals and PDF: needs scipy, matplotlib
    python dl/state_series.py --weekly --run results/weekly/dl/train2023_mining   # the weekly model (dl/weekly/train_weekly.py)

The trained model (model.pt, fitted to years <= train_end) is run again on every locality-month with a full history
window, from the panel's first such month to the test year: no retraining. Per state and month:
  observed   cases in the page's localities
  predicted  sum over localities of the hurdle-NB mean
  lo, hi     95% predictive interval of the state total: the total's mean and variance are the sums of the
             localities' (each a hurdle NB with its own mu and p0, the fitted size), and the total is taken as a
             negative binomial with that mean and variance. This is count noise given the model only: localities are
             treated as independent and the model's own uncertainty (one training run, point estimates) is left out,
             so the interval is too narrow; out-of-sample misses beyond it are expected.
Writes <run>/state_series.csv (state totals with variances; no locality rows), state_series_intervals.csv and state_series.pdf.
"""
import argparse
import sys
from pathlib import Path

import json

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[1]


def load(run, panel_path, device, weekly=False):
    import torch
    import train as T
    from model import Forecaster
    Panel = T.Panel
    if weekly:
        sys.path.insert(0, str(Path(__file__).resolve().parent / "weekly"))
        from train_weekly import WeeklyForecaster as Forecaster, WeeklyPanel as Panel
    ck = torch.load(Path(run) / "model.pt", map_location="cpu", weights_only=False)
    a = ck["args"]; dev = T.pick_device(device)
    panel = Panel(Path(panel_path or a["panel"].replace("/n/home01/jsheen", str(Path.home()))).expanduser(), a["window"], dev)
    model = Forecaster(panel.n_feat, panel.n_loc, int(panel.state.max()) + 1, window=a["window"], d=a["d"], heads=a["heads"],
                       layers=a["layers"], loc_dim=a["loc_dim"], dropout=a["dropout"])
    model.load_state_dict(ck["state_dict"]); model.to(dev).eval()
    return model, panel, a


def hurdle_moments(mu, p0, s):
    """Mean and variance of the hurdle NB (zero with probability p0, else a zero-truncated NB(mu, s))."""
    f0 = np.exp(s * np.log(s / (s + mu)))
    pos = np.maximum(1 - f0, 1e-12)
    m1 = mu / pos
    m2 = (mu + mu ** 2 / s + mu ** 2) / pos
    mean = (1 - p0) * m1
    return mean, (1 - p0) * m2 - mean ** 2


def series(run, panel_path, device, weekly=False):
    import torch
    import train as T
    model, panel, a = load(run, panel_path, device, weekly)
    per = panel.week if weekly else panel.month
    s = model.log_size.exp().item()
    years = sorted(set(panel.year[panel.window:].tolist()))
    states = dict(zip(panel.meta["uf_codes"], panel.meta["states"]))
    st_of_loc = np.array([states[u] for u in panel.uf])
    out = []
    for yr in years:
        loc, t = panel.pairs([yr])
        lm, lp, y = T.predict(model, panel, loc, t)
        mu, p0 = lm.exp().cpu().numpy().astype(float), torch.sigmoid(lp).cpu().numpy().astype(float)
        mean, var = hurdle_moments(mu, p0, s)
        li, ti = loc.cpu().numpy(), t.cpu().numpy()
        df = pd.DataFrame({"state": st_of_loc[li], "year": panel.year[ti], "period": per[ti],
                           "observed": y.cpu().numpy().astype(float), "predicted": mean, "var": var})
        out.append(df.groupby(["state", "year", "period"], as_index=False).sum())
        print(f"  {yr}: {len(df):,} locality-periods, observed {df.observed.sum():,.0f}, predicted {df.predicted.sum():,.0f}", flush=True)
    d = pd.concat(out)
    tot = d.groupby(["year", "period"], as_index=False)[["observed", "predicted", "var"]].sum().assign(state="All states")
    d = pd.concat([tot, d], ignore_index=True)
    d["sample"] = np.where(d.year > a["train_end"], "out of sample", "in sample")
    return d, a


def intervals(d):
    from scipy import stats
    m, v = d.predicted.to_numpy(), np.maximum(d["var"].to_numpy(), d.predicted.to_numpy() * (1 + 1e-9))
    n, p = m ** 2 / (v - m), m / v
    d["lo"], d["hi"] = stats.nbinom.ppf(0.025, n, p), stats.nbinom.ppf(0.975, n, p)
    return d


def period_dates(x, weekly):
    if not weekly:
        return pd.to_datetime(dict(year=x.year, month=x.period, day=15))
    sys.path.insert(0, str(ROOT / "pipeline/weekly"))
    from epiweek import week_start
    return pd.to_datetime([week_start(int(y), int(w)) for y, w in zip(x.year, x.period)]) + pd.Timedelta(days=3)


def plot(d, a, pdf, label="transformer + mining"):
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(pdf) as pp:
        for st in state_order(d):
            page(d, a, pp, st, label)


def state_order(d):
    return ["All states"] + d[d["state"] != "All states"].groupby("state")["observed"].sum().sort_values(ascending=False).index.tolist()


def page(ds, a, pp, st, label):
    """One page for state st: a column per series in ds (one data frame, or [monthly, weekly]), with the whole
    period on top and the last three years below."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ds = [ds] if isinstance(ds, pd.DataFrame) else ds
    test = a["train_end"] + 1
    C_IN, C_OUT, C_OBS = "#257de0", "#f47230", "#191919"
    fig, axes = plt.subplots(2, len(ds), figsize=(11 if len(ds) == 1 else 16, 8.5), squeeze=False)
    first = []
    for j, d in enumerate(ds):
        d = d.rename(columns={"month": "period", "week": "period"})
        weekly = d.period.max() > 12
        unit = "week" if weekly else "month"
        x = d[d["state"] == st].sort_values(["year", "period"])
        first.append(int(x.year.min()))
        date = period_dates(x, weekly)
        o, ins = x[x["sample"] == "out of sample"], x[x["sample"] == "in sample"]
        cover = np.mean((o.observed >= o.lo) & (o.observed <= o.hi)) if len(o) else np.nan
        cover_in = np.mean((ins.observed >= ins.lo) & (ins.observed <= ins.hi))
        for ax, zoom in zip(axes[:, j], [False, True]):
            keep = (x.year >= test - 2).to_numpy() if zoom else np.ones(len(x), bool)
            for smp, col in [("in sample", C_IN), ("out of sample", C_OUT)]:
                k = keep & (x["sample"] == smp).to_numpy()
                ax.fill_between(date[k], x.lo[k], x.hi[k], color=col, alpha=.2, lw=0)
                ax.plot(date[k], x.predicted[k], color=col, lw=1.4 if weekly else 1.6, label=f"Predicted, {smp} (95% interval)")
            ax.plot(date[keep], x.observed[keep], color=C_OBS, lw=0.8 if weekly else 1.1,
                    marker="o" if zoom and not weekly else None, ms=2.5, label="Observed")
            ax.axvline(pd.Timestamp(test, 1, 1), color="#999", ls="--", lw=1)
            ax.set_ylabel(f"Cases per {unit}"); ax.grid(alpha=.25); ax.set_ylim(bottom=0)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if zoom:
                ax.set_title(f"{unit.capitalize()}ly, {test - 2}–{test}", loc="left", fontsize=10, color="#555")
            else:
                ax.set_title(f"{unit.capitalize()}ly, {first[-1]}–{test}\n{test}: observed {o.observed.sum():,.0f}, predicted "
                             f"{o.predicted.sum():,.0f} ({o.predicted.sum() / max(o.observed.sum(), 1):.0%}); {unit}s inside the "
                             f"interval: {cover:.0%} in {test}, {cover_in:.0%} in sample", loc="left", fontsize=9, color="#555")
    fig.suptitle(f"{st}: {label}, fit to years up to {a['train_end']}, predicting {test}", x=0.04, ha="left",
                 fontsize=13, weight="bold")
    h, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l_, loc="upper left", bbox_to_anchor=(0.04, 0.955), fontsize=8.5, frameon=False, ncol=3)
    fig.text(0.04, 0.012, "Interval: count noise given the model, localities independent; leaves out the model's own uncertainty, "
             "so it is too narrow.  Cases: positive exams in the page's localities (state of infection).", fontsize=8, color="#777")
    fig.tight_layout(rect=(0.02, 0.03, 1, 0.92))
    pp.savefig(fig); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(ROOT / "results/dl/train2023_mining"))
    ap.add_argument("--panel", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--weekly", action="store_true")
    a = ap.parse_args()
    run = Path(a.run)
    if not a.plot_only:
        d, args = series(run, a.panel, a.device, a.weekly)
        d.to_csv(run / "state_series.csv", index=False, float_format="%.6g")
        (run / "state_series_args.json").write_text(json.dumps({"train_end": args["train_end"]}))
        try:
            import matplotlib, scipy  # noqa: F401,E401
        except ImportError:
            print(f"Wrote {run / 'state_series.csv'}; for the PDF run again with --plot-only where scipy and matplotlib are installed")
            return
    d = intervals(pd.read_csv(run / "state_series.csv").replace({"state": {"Amazônas": "Amazonas"}}))
    args = json.loads((run / "state_series_args.json").read_text())
    d.drop(columns="var").to_csv(run / "state_series_intervals.csv", index=False, float_format="%.6g")
    plot(d, args, run / "state_series.pdf")
    print(f"Wrote {run / 'state_series.csv'} and {run / 'state_series.pdf'}")


if __name__ == "__main__":
    main()
