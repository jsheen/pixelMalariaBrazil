"""Compare hold-out predictions of the INLA fit and the transformer on the same locality-months.

    python dl/compare.py --inla results/locality_models_2km_train2023/caselags/holdout_2024 \
                         --dl results/dl/train2023/holdout_2024 [--out results/dl/compare_2024.csv]

Scores, as in cluster/predict_holdout.R:
  - fixed monthly budget: each month visit the top X% of localities by each rule (random tie-breaking),
    share of the year's cases in the visited locality-months
  - log-likelihood per locality-month under each model's own hurdle NB
  - total predicted vs observed cases, correlation of predicted with observed
Rules: INLA, transformer, cases last month, and a 50/50 rank blend of each model with last month's cases.
Writes only summary numbers (no locality counts).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import hurdle_nll  # noqa: E402

BUDGETS = [0.0025, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 0.50]
KEY = ["unique_id", "year", "month"]


def hyper(fit_dir):
    hp = pd.read_csv(Path(fit_dir) / "All_locality_hyperpar.csv")
    get = lambda pat: float(hp.loc[hp.term.str.contains(pat), "0.5quant"].iloc[0])
    return get("^size"), get("zero-probability")


def capture(d, score, budget, rng):
    d = d.assign(_s=score, _r=rng.random(len(d)))
    d = d.sort_values(["year", "month", "_s", "_r"], ascending=[True, True, False, False])
    rank = d.groupby(["year", "month"]).cumcount()
    n = d.groupby(["year", "month"])["cases"].transform("size")
    return d.cases[rank < np.ceil(budget * n)].sum() / d.cases.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inla", required=True, help="INLA hold-out folder (has All_predictions.csv.gz)")
    ap.add_argument("--dl", required=True, help="transformer hold-out folder")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    inla = pd.read_csv(Path(a.inla) / "All_predictions.csv.gz", dtype={"unique_id": str})
    dl = pd.read_csv(Path(a.dl) / "All_predictions.csv.gz", dtype={"unique_id": str})
    d = inla[KEY + ["cases", "expected", "eta"]].merge(
        dl[KEY + ["cases", "cases_lag1", "expected", "eta", "p0"]], on=KEY, suffixes=("_inla", "_dl"))
    print(f"INLA rows {len(inla):,}, transformer rows {len(dl):,}, matched {len(d):,}")
    bad = (d.cases_inla != d.cases_dl).sum()
    if bad:
        raise SystemExit(f"{bad} matched rows disagree on observed cases: check the two used the same data")
    d = d.rename(columns={"cases_inla": "cases"})

    y = torch.tensor(d.cases.values, dtype=torch.float64)
    s_i, p0_i = hyper(Path(a.inla).parent)
    s_d, _ = hyper(Path(a.dl).parent)
    nll_i = hurdle_nll(y, torch.tensor(d.eta_inla.values), torch.full_like(y, np.log(p0_i / (1 - p0_i))),
                       torch.tensor(np.log(s_i), dtype=torch.float64)).item()
    nll_d = hurdle_nll(y, torch.tensor(d.eta_dl.values), torch.tensor(np.log(d.p0.values / (1 - d.p0.values))),
                       torch.tensor(np.log(s_d), dtype=torch.float64)).item()

    pr = lambda x: d.assign(_x=x).groupby(["year", "month"])["_x"].rank(pct=True).values
    lag = d.cases_lag1.values.astype(float)
    rules = {"INLA (case lags)": d.expected_inla.values, "Transformer": d.expected_dl.values,
             "Cases last month": lag,
             "Blend 50/50: INLA + last month": 0.5 * pr(lag) + 0.5 * pr(d.expected_inla.values),
             "Blend 50/50: transformer + last month": 0.5 * pr(lag) + 0.5 * pr(d.expected_dl.values)}
    rows = []
    for name, score in rules.items():
        rng = np.random.default_rng(324)
        rows += [{"rule": name, "budget": b, "share_cases": capture(d, score, b, rng)} for b in BUDGETS]
    cap = pd.DataFrame(rows)
    wide = cap.pivot(index="budget", columns="rule", values="share_cases")[list(rules)]
    pd.set_option("display.width", 200)
    print("\nShare of the year's cases reached, visiting the top X% of localities each month")
    print((100 * wide).round(1).to_string())

    fit = pd.DataFrame({"model": ["INLA (case lags)", "Transformer"],
                        "nll_per_locality_month": [nll_i, nll_d],
                        "predicted_cases": [d.expected_inla.sum(), d.expected_dl.sum()],
                        "observed_cases": [d.cases.sum()] * 2,
                        "cor_predicted_observed": [np.corrcoef(d.cases, d.expected_inla)[0, 1],
                                                   np.corrcoef(d.cases, d.expected_dl)[0, 1]]})
    print("\nFit to the hold-out year (lower NLL is better)")
    print(fit.round(4).to_string(index=False))
    out = Path(a.out or Path(a.dl).parent.parent / f"compare_{int(d.year.iloc[0])}.csv")
    pd.concat([cap.assign(metric="share_cases"),
               fit.melt(id_vars="model", var_name="metric").rename(columns={"model": "rule"})]).to_csv(out, index=False)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
