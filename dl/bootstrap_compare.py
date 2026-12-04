"""Bootstrap confidence intervals for the hold-out comparison in compare.py.

    python dl/bootstrap_compare.py --inla results/holdout_2km/train2023/caselags/holdout_2024 \
                                   --dl results/dl/train2023/holdout_2024 [--reps 2000] [--out ...]
    python dl/bootstrap_compare.py --inla results/holdout_2km/train2023/caselags/holdout_2024 \
        --realtime ~/pixelMalariaBrazil_secrets/realtime/inla_realtime_2024.csv.gz \
        --dl-realtime results/dl/train2023/realtime_2024/All_predictions.csv.gz

Hindsight (default): final inputs, scored on calendar-month cases. Real time (--realtime): inputs as known on the
10th with and without the nowcast, scored on the cases notified from the 10th to the 9th of the next month.

Resamples municipalities with replacement (the first part of unique_id), keeping all of a municipality's
localities and months together, since nearby localities are correlated. All rules are scored on the same
resample, so the differences between rules are paired. Each month the visit budget is the top X% of the
resampled localities, as in compare.py. Rule scores are held fixed (the 50/50 blends use ranks from the
full data). Tie-breaking is one fixed random order, so point estimates can differ from compare.py in the
last digit where many localities tie (mostly "Cases last month" at large budgets).
Writes only summary numbers (no locality counts), to results/dl/bootstrap_[realtime_]<year>.csv, or
..._<year>_mining.csv when --inla is the run with mining (.../caselags/mining/holdout_<year>; pass the matching
transformer run and real-time files).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import BUDGETS, KEY, hyper  # noqa: E402
from model import hurdle_nll  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

PAIRS = [("Transformer", "INLA (case lags)"), ("Transformer", "Cases last month"),
         ("INLA (case lags)", "Cases last month"),
         ("Blend 50/50: transformer + last month", "Cases last month"),
         ("Blend 50/50: INLA + last month", "Cases last month")]


def load(inla_dir, dl_dir):
    inla = pd.read_csv(Path(inla_dir) / "All_predictions.csv.gz", dtype={"unique_id": str})
    dl = pd.read_csv(Path(dl_dir) / "All_predictions.csv.gz", dtype={"unique_id": str})
    d = inla[KEY + ["cases", "expected", "eta"]].merge(
        dl[KEY + ["cases", "cases_lag1", "expected", "eta", "p0"]], on=KEY, suffixes=("_inla", "_dl"))
    if (d.cases_inla != d.cases_dl).any():
        raise SystemExit("matched rows disagree on observed cases")
    d = d.rename(columns={"cases_inla": "cases"}).sort_values(["year", "month", "unique_id"], ignore_index=True)
    sizes = d.groupby(["year", "month"]).size()
    if sizes.nunique() != 1:
        raise SystemExit("months have different sets of localities; this script assumes the same set each month")
    return d, len(sizes), int(sizes.iloc[0])


def row_nll(d, inla_dir, dl_dir):
    y = torch.tensor(d.cases.values, dtype=torch.float64)
    s_i, p0_i = hyper(Path(inla_dir).parent)
    s_d, _ = hyper(Path(dl_dir).parent)
    nll_i = hurdle_nll(y, torch.tensor(d.eta_inla.values), torch.full_like(y, np.log(p0_i / (1 - p0_i))),
                       torch.tensor(np.log(s_i), dtype=torch.float64), reduction="none")
    nll_d = hurdle_nll(y, torch.tensor(d.eta_dl.values), torch.tensor(np.log(d.p0.values / (1 - d.p0.values))),
                       torch.tensor(np.log(s_d), dtype=torch.float64), reduction="none")
    return nll_i.numpy(), nll_d.numpy()


def captured(w, cases, order, n_months, n_loc, budgets):
    """Weighted cases reached by visiting the top ceil(budget * N) locality copies each month, per budget."""
    wp = w[order].reshape(n_months, n_loc)
    cp = cases[order].reshape(n_months, n_loc)
    cw = np.cumsum(wp, axis=1)
    cc = np.cumsum(wp * cp, axis=1)
    k = np.ceil(np.asarray(budgets) * cw[0, -1])          # same localities every month, so same N
    out = np.zeros(len(budgets))
    for m in range(n_months):
        i = np.searchsorted(cw[m], k, side="right")       # positions < i are fully visited
        full_w = np.where(i > 0, cw[m, np.maximum(i - 1, 0)], 0.0)
        full_c = np.where(i > 0, cc[m, np.maximum(i - 1, 0)], 0.0)
        part = np.where(i < n_loc, (k - full_w) * cp[m, np.minimum(i, n_loc - 1)], 0.0)
        out += full_c + part
    return out


def hurdle_mean_np(mu, size, p0):
    return (1 - p0) * mu / -np.expm1(-size * np.log1p(mu / size))


def setup_hindsight(a):
    """Final inputs; scored on calendar-month cases (the hold-out, as compare.py)."""
    d, n_months, n_loc = load(a.inla, a.dl)
    nll_i, nll_d = row_nll(d, a.inla, a.dl)
    pr = lambda x: d.assign(_x=x).groupby(["year", "month"])["_x"].rank(pct=True).values
    lag = d.cases_lag1.values.astype(float)
    rules = {"INLA (case lags)": d.expected_inla.values, "Transformer": d.expected_dl.values,
             "Cases last month": lag,
             "Blend 50/50: INLA + last month": 0.5 * pr(lag) + 0.5 * pr(d.expected_inla.values),
             "Blend 50/50: transformer + last month": 0.5 * pr(lag) + 0.5 * pr(d.expected_dl.values)}
    return dict(d=d, n_months=n_months, n_loc=n_loc, cases=d.cases.values.astype(float), rules=rules, pairs=PAIRS,
                nll={"INLA (case lags)": nll_i, "Transformer": nll_d},
                expected={"INLA (case lags)": d.expected_inla.values, "Transformer": d.expected_dl.values})


RT_PAIRS = [("Transformer + nowcast", "INLA + nowcast"), ("Transformer + nowcast", "Last month's cases, as entered"),
            ("INLA + nowcast", "Last month's cases, as entered"),
            ("INLA + nowcast", "INLA, no nowcast"), ("Transformer + nowcast", "Transformer, no nowcast")]


def setup_realtime(a):
    """Inputs as known on the 10th (app/prepare_realtime_data.R, dl/predict_realtime.py); scored on the cases
    notified in each planning window (the 10th to the 9th of the next month), as the page's Targeting tab."""
    ir = pd.read_csv(Path(a.realtime).expanduser(), dtype={"unique_id": str})
    dl = pd.read_csv(Path(a.dl_realtime).expanduser(), dtype={"unique_id": str})
    d = ir.merge(dl[KEY + ["expected_nc", "expected_rep"]], on=KEY)
    d = d.sort_values(["year", "month", "unique_id"], ignore_index=True)
    sizes = d.groupby(["year", "month"]).size()
    if sizes.nunique() != 1:
        raise SystemExit("months have different sets of localities")
    size, p0 = hyper(Path(a.inla).parent)
    e_nc = hurdle_mean_np(np.exp(d.eta_final + d.d_other + d.d_nc).values, size, p0)
    e_rep = hurdle_mean_np(np.exp(d.eta_final + d.d_other + d.d_rep).values, size, p0)
    print(f"Real time: {len(d):,} locality-months matched ({len(ir):,} INLA, {len(dl):,} transformer)")
    rules = {"INLA + nowcast": e_nc, "Transformer + nowcast": d.expected_nc.values,
             "Last month's cases, as entered": d.lag_rep.values.astype(float),
             "INLA, no nowcast": e_rep, "Transformer, no nowcast": d.expected_rep.values}
    return dict(d=d, n_months=len(sizes), n_loc=int(sizes.iloc[0]), cases=d.window_cases.values.astype(float),
                rules=rules, pairs=RT_PAIRS, nll={},
                expected={"INLA + nowcast": e_nc, "Transformer + nowcast": d.expected_nc.values})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inla", required=True, help="INLA hold-out folder (its parent has the hyperparameters)")
    ap.add_argument("--dl", default=None, help="transformer hold-out folder (hindsight mode)")
    ap.add_argument("--realtime", default=None, help="inla_realtime_<year>.csv.gz: switches to real-time mode")
    ap.add_argument("--dl-realtime", default=None, help="the transformer's realtime_<year>/All_predictions.csv.gz")
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=324)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    S = setup_realtime(a) if a.realtime else setup_hindsight(a)
    d, n_months, n_loc, cases, rules, pairs = S["d"], S["n_months"], S["n_loc"], S["cases"], S["rules"], S["pairs"]
    rng = np.random.default_rng(a.seed)
    muni_codes, muni = np.unique(d.unique_id.str.split("_").str[0].values, return_inverse=True)
    n_muni = len(muni_codes)
    month_id = np.repeat(np.arange(n_months), n_loc)
    tie = rng.random(len(d))
    orders = {r: np.lexsort((-tie, -s, month_id)) for r, s in rules.items()}   # by month, score desc, random ties

    def stats(w):
        total = (w * cases).sum()
        res = {("share", r, b): v for r, o in orders.items()
               for b, v in zip(BUDGETS, captured(w, cases, o, n_months, n_loc, BUDGETS) / total)}
        for r, v in S["nll"].items():
            res[("nll", r, None)] = (w * v).sum() / w.sum()
        for r, v in S["expected"].items():
            res[("pred_over_obs", r, None)] = (w * v).sum() / total
        return res

    point = stats(np.ones(len(d)))
    boot = []
    for rep in range(a.reps):
        wm = rng.multinomial(n_muni, np.full(n_muni, 1 / n_muni)).astype(float)
        boot.append(stats(wm[muni]))
        if (rep + 1) % 500 == 0:
            print(f"  {rep + 1} / {a.reps} resamples", flush=True)
    boot = pd.DataFrame(boot)

    rows = []
    for key, est in point.items():
        lo, hi = np.percentile(boot[key], [2.5, 97.5])
        rows.append({"metric": key[0], "rule": key[1], "budget": key[2], "estimate": est, "lo95": lo, "hi95": hi})
    nll_pairs = [tuple(S["nll"])[::-1]] if len(S["nll"]) == 2 else []
    for metric, keys, prs in [("share", BUDGETS, pairs), ("nll", [None], nll_pairs)]:
        for r1, r2 in prs:
            for b in keys:
                diff = boot[(metric, r1, b)] - boot[(metric, r2, b)]
                lo, hi = np.percentile(diff, [2.5, 97.5])
                rows.append({"metric": f"{metric}_diff", "rule": f"{r1} - {r2}", "budget": b,
                             "estimate": point[(metric, r1, b)] - point[(metric, r2, b)], "lo95": lo, "hi95": hi,
                             "share_reps_above_0": (diff > 0).mean()})
    rows += [{"metric": "meta", "rule": "resamples", "estimate": a.reps},
             {"metric": "meta", "rule": "municipalities", "estimate": n_muni},
             {"metric": "meta", "rule": "realtime", "estimate": int(bool(a.realtime))}]
    rows += [{"metric": "rule_order", "rule": r, "estimate": i} for i, r in enumerate(rules)]
    rows += [{"metric": "pair_order", "rule": f"{p} - {q}", "estimate": i} for i, (p, q) in enumerate(pairs)]
    res = pd.DataFrame(rows)

    pd.set_option("display.width", 240)
    fmt = lambda t, s=100: (f"{s * t.estimate:5.1f} [{s * t.lo95:5.1f}, {s * t.hi95:5.1f}]")
    print(f"\n{n_muni} municipalities, {n_loc:,} localities, {n_months} months; {a.reps} resamples of municipalities"
          + ("; real time, scored on planning-window cases" if a.realtime else ""))
    print("\nShare of the year's cases reached (%), 95% interval")
    sh = res[res.metric == "share"].assign(txt=lambda x: x.apply(fmt, axis=1))
    print(sh.pivot(index="budget", columns="rule", values="txt")[list(rules)].to_string())
    print("\nDifferences in share reached (percentage points), 95% interval; share of resamples above 0")
    df = res[res.metric == "share_diff"].assign(
        txt=lambda x: x.apply(lambda t: f"{fmt(t)} {t.share_reps_above_0:4.2f}", axis=1))
    print(df.pivot(index="budget", columns="rule", values="txt")[[f"{p} - {q}" for p, q in pairs]].to_string())
    print("\nFit")
    for m, lab in [("nll", "NLL per locality-month"), ("nll_diff", "NLL difference"),
                   ("pred_over_obs", "predicted / observed cases")]:
        for t in res[res.metric == m].itertuples():
            print(f"  {lab:28s} {t.rule:32s} {t.estimate:.4f} [{t.lo95:.4f}, {t.hi95:.4f}]")
    yr = int(d.year.iloc[0])
    sfx = "_mining" if Path(a.inla).parent.name == "mining" else ""
    out = Path(a.out or ROOT / "results/dl" / f"bootstrap_{'realtime_' if a.realtime else ''}{yr}{sfx}.csv")
    res.to_csv(out, index=False)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
