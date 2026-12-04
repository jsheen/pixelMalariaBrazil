"""Mining ablation: each model with vs without the mining inputs, on the 2024 hold-out.

    python dl/compare_mining.py [--reps 2000] [--realtime]

Reads the four hold-out runs (INLA case lags and the transformer, each without and with mining) and scores them as
dl/bootstrap_compare.py does: each month, visit the top X% of localities nationally by each run's expected cases,
and count the share of the year's cases reached. Paired differences (with minus without mining) come from the same
municipality cluster bootstrap. Besides all localities, the share reached is also given for the cases in subsets
where mining should matter most (the plan stays national): localities near mining, Pará and Roraima.

"Near mining": in 2024, at least 1 ha of distance-weighted garimpo or illegal-mining clearing at the 10 km scale
(mine_map_w10 or mine_alerta_w10 >= log(2)). Writes only summary numbers to results/dl/mining_ablation_2024.csv.

--realtime: the plans made on the 10th (inputs as known then, with the nowcast; app/prepare_realtime_data.R and
dl/predict_realtime.py for each run), scored on the cases notified from the 10th to the 9th of the next month, as the
page's real-time mode -> results/dl/mining_ablation_realtime_2024.csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bootstrap_compare import captured, hurdle_mean_np  # noqa: E402
from compare import KEY, hyper  # noqa: E402
from model import hurdle_nll  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUNS = {"INLA": ROOT / "results/holdout_2km/train2023/caselags/holdout_2024",
        "INLA + mining": ROOT / "results/holdout_2km/train2023/caselags/mining/holdout_2024",
        "Transformer": ROOT / "results/dl/train2023/holdout_2024",
        "Transformer + mining": ROOT / "results/dl/train2023_mining/holdout_2024"}
PAIRS = [("INLA + mining", "INLA"), ("Transformer + mining", "Transformer")]
BUDGETS = [0.01, 0.05, 0.10]
FEATURES = Path("~/pixelMalariaBrazil_secrets/twokm/mining_features.csv.gz").expanduser()
RTDIR = Path("~/pixelMalariaBrazil_secrets/realtime").expanduser()


def load_realtime():
    """Expected cases per run as planned on the 10th (with the nowcast), and the planning-window cases."""
    d = None
    for i, (run, p) in enumerate(RUNS.items()):
        if run.startswith("INLA"):
            x = pd.read_csv(RTDIR / f"inla_realtime_2024{'_mining' if 'mining' in run else ''}.csv.gz", dtype={"unique_id": str})
            size, p0 = hyper(p.parent)
            x[f"expected_{i}"] = hurdle_mean_np(np.exp(x.eta_final + x.d_other + x.d_nc), size, p0)
            x = x[KEY + [f"expected_{i}", "window_cases"]]
        else:
            x = pd.read_csv(p.parent / "realtime_2024/All_predictions.csv.gz", dtype={"unique_id": str})
            x = x[KEY + ["expected_nc"]].rename(columns={"expected_nc": f"expected_{i}"})
        d = x if d is None else d.merge(x, on=KEY, suffixes=("", "_y"))
        if "window_cases_y" in d:
            if (d.window_cases != d.window_cases_y).any():
                raise SystemExit(f"{run}: window cases disagree")
            d = d.drop(columns="window_cases_y")
    return d.rename(columns={"window_cases": "cases"})


def nll(run, d, col):
    y = torch.tensor(d.cases.values, dtype=torch.float64)
    size, p0 = hyper(RUNS[run].parent)
    lp0 = (torch.tensor(np.log(d[f"p0_{col}"].values / (1 - d[f"p0_{col}"].values))) if f"p0_{col}" in d
           else torch.full_like(y, np.log(p0 / (1 - p0))))
    return hurdle_nll(y, torch.tensor(d[f"eta_{col}"].values), lp0, torch.tensor(np.log(size), dtype=torch.float64),
                      reduction="none").numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=324)
    ap.add_argument("--realtime", action="store_true")
    a = ap.parse_args()

    d = None
    for i, (run, p) in enumerate([] if a.realtime else RUNS.items()):
        x = pd.read_csv(p / "All_predictions.csv.gz", dtype={"unique_id": str})
        keep = KEY + ["cases", "expected", "eta"] + (["p0"] if "p0" in x else []) + (["state_name"] if i == 0 else [])
        x = x[keep].rename(columns={c: f"{c}_{i}" for c in ["expected", "eta", "p0"]})
        d = x if d is None else d.merge(x, on=KEY, suffixes=("", "_y"))
        if "cases_y" in d:
            if (d.cases != d.cases_y).any():
                raise SystemExit(f"{run}: observed cases disagree")
            d = d.drop(columns="cases_y")
    if a.realtime:
        d = load_realtime()
        st = pd.read_csv(RUNS["INLA"] / "All_predictions.csv.gz", dtype={"unique_id": str}, usecols=["unique_id", "state_name"])
        d = d.merge(st.drop_duplicates("unique_id"), on="unique_id", how="left")
    d = d.sort_values(["year", "month", "unique_id"], ignore_index=True)
    sizes = d.groupby(["year", "month"]).size()
    if sizes.nunique() != 1:
        raise SystemExit("months have different sets of localities")
    n_months, n_loc = len(sizes), int(sizes.iloc[0])

    f = pd.read_csv(FEATURES, dtype={"unique_id": str}, usecols=["unique_id", "year", "mine_map_w10", "mine_alerta_w10"])
    f = f[f.year == d.year.iloc[0]].groupby("unique_id")[["mine_map_w10", "mine_alerta_w10"]].max()
    near_ids = set(f.index[(f.mine_map_w10 >= np.log(2)) | (f.mine_alerta_w10 >= np.log(2))])
    subsets = {"All localities": np.ones(len(d), bool), "Near mining": d.unique_id.isin(near_ids).values,
               "Pará": (d.state_name == "Pará").values, "Roraima": (d.state_name == "Roraima").values}

    cases = d.cases.values.astype(float)
    runs = list(RUNS)
    nlls = {} if a.realtime else {r: nll(r, d, i) for i, r in enumerate(runs)}
    rng = np.random.default_rng(a.seed)
    muni_codes, muni = np.unique(d.unique_id.str.split("_").str[0].values, return_inverse=True)
    month_id = np.repeat(np.arange(n_months), n_loc)
    tie = rng.random(len(d))
    orders = {r: np.lexsort((-tie, -d[f"expected_{i}"].values, month_id)) for i, r in enumerate(runs)}

    def stats(w):
        res = {}
        for s, m in subsets.items():
            c = cases * m; tot = (w * c).sum()
            for r, o in orders.items():
                for b, v in zip(BUDGETS, captured(w, c, o, n_months, n_loc, BUDGETS) / tot):
                    res[("share", s, r, b)] = v
        for i, r in enumerate(runs):
            if not nlls:
                continue
            res[("nll", "All localities", r, None)] = (w * nlls[r]).sum() / w.sum()
            res[("pred_over_obs", "All localities", r, None)] = (w * d[f"expected_{i}"].values).sum() / (w * cases).sum()
        return res

    point = stats(np.ones(len(d)))
    boot = []
    for rep in range(a.reps):
        wm = rng.multinomial(len(muni_codes), np.full(len(muni_codes), 1 / len(muni_codes))).astype(float)
        boot.append(stats(wm[muni]))
        if (rep + 1) % 500 == 0:
            print(f"  {rep + 1} / {a.reps} resamples", flush=True)
    boot = pd.DataFrame(boot)

    rows = []
    for k, est in point.items():
        lo, hi = np.percentile(boot[k], [2.5, 97.5])
        rows.append(dict(metric=k[0], subset=k[1], rule=k[2], budget=k[3], estimate=est, lo95=lo, hi95=hi))
    for k in point:
        for r1, r2 in PAIRS:
            if k[2] != r1:
                continue
            k2 = (k[0], k[1], r2, k[3]); diff = boot[k] - boot[k2]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            rows.append(dict(metric=f"{k[0]}_diff", subset=k[1], rule=f"{r1} - {r2}", budget=k[3],
                             estimate=point[k] - point[k2], lo95=lo, hi95=hi, share_reps_above_0=(diff > 0).mean()))
    res = pd.DataFrame(rows)
    out = ROOT / f"results/dl/mining_ablation_{'realtime_' if a.realtime else ''}2024.csv"
    res.to_csv(out, index=False)

    print(f"\n{len(muni_codes)} municipalities, {n_loc:,} localities, {n_months} months, {a.reps} resamples; "
          f"near mining: {len(near_ids):,} localities")
    print("Cases per subset: " + ", ".join(f"{s} {cases[m].sum():,.0f}" for s, m in subsets.items()))
    pc = lambda t: f"{100 * t.estimate:5.1f} [{100 * t.lo95:5.1f}, {100 * t.hi95:5.1f}]"
    for s in subsets:
        print(f"\n== {s}: share of cases reached (%)")
        x = res[(res.metric == "share") & (res.subset == s)].assign(txt=lambda t: t.apply(pc, axis=1))
        print(x.pivot(index="budget", columns="rule", values="txt")[runs].to_string())
        x = res[(res.metric == "share_diff") & (res.subset == s)].assign(
            txt=lambda t: t.apply(lambda u: f"{pc(u)} {u.share_reps_above_0:4.2f}", axis=1))
        print("  with - without mining (points), share of resamples > 0")
        print(x.pivot(index="budget", columns="rule", values="txt").to_string())
    print("\n== Fit")
    for m in ["nll", "nll_diff", "pred_over_obs"]:
        for t in res[res.metric == m].itertuples():
            print(f"  {m:14s} {t.rule:36s} {t.estimate:.4f} [{t.lo95:.4f}, {t.hi95:.4f}]")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
