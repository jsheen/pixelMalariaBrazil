"""Page-ready copy of an INLA zeroinflatednbinomial2 fit, so the page's hurdle formulas apply unchanged.

    python app/neighbours/zinb2_page_run.py --fit results/holdout_2km/train2023_zinb2_nb10/caselags/mining \
        --out results/page/inla_zinb2_nb10_monthly
    python app/neighbours/zinb2_page_run.py --weekly --fit results/weekly/holdout_2km/train2023_fixrho_zinb2_nb10_4wk \
        --out results/page/inla_zinb2_nb10_4wk_weekly

zinb2 is a mixture: P(Y=0) = p + (1-p) NB(0 | mu, s) with p = 1 - (mu/(1+mu))^alpha, and Y>0 follows the zero-
truncated NB, which is a hurdle NB with a per-row zero-probability p0 = p + (1-p)(s/(s+mu))^s. So the page's
hurdle mean (1-p0) mu / (1 - (s/(s+mu))^s) = (1-p) mu, zinb2's E[Y], and P(Y>=k) come out right.
Writes <out>/All_locality_hyperpar.csv (the fit's, plus a "zero-probability (mean over rows; per row in
All_predictions)" row the page shows as a summary), and <out>/holdout_<year>/All_predictions.csv.gz with a p0
column; links the fit's other files (All_prep.rds, All_locality.csv, contributions, ...). Holds case counts: local only.
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def p0_zinb2(mu, s, alpha):
    p = 1 - (mu / (1 + mu)) ** alpha
    return p + (1 - p) * (s / (s + mu)) ** s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--weekly", action="store_true"); ap.add_argument("--year", type=int, default=2024)
    a = ap.parse_args()
    fit, out = (ROOT / a.fit).resolve(), ROOT / a.out
    hp = pd.read_csv(fit / "All_locality_hyperpar.csv")
    s = float(hp.loc[hp.term.str.startswith("size"), "0.5quant"].iloc[0])
    alpha = float(hp.loc[hp.term.str.contains("alpha"), "0.5quant"].iloc[0])
    hd = out / f"holdout_{a.year}"; hd.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(fit / f"holdout_{a.year}/All_predictions.csv.gz", dtype={"unique_id": str})
    mu = np.exp(d.eta.to_numpy())
    d["p0"] = p0_zinb2(mu, s, alpha)
    chk = (1 - d.p0) * mu / -np.expm1(-s * np.log1p(mu / s))
    err = np.nanmax(np.abs(chk - d.expected) / np.maximum(d.expected, 1e-3))
    d.to_csv(hd / "All_predictions.csv.gz", index=False, float_format="%.6g")
    row = hp.iloc[[0]].copy(); row["term"] = "zero-probability (mean over rows; per row in All_predictions)"
    for c in [c for c in hp.columns if c != "term"]:
        row[c] = d.p0.mean()
    pd.concat([hp, row]).to_csv(out / "All_locality_hyperpar.csv", index=False)
    for f in fit.iterdir():
        if f.is_file() and f.name != "All_locality_hyperpar.csv" and not (out / f.name).exists():
            os.symlink(f, out / f.name)
    for f in (fit / f"holdout_{a.year}").iterdir():
        if f.name != "All_predictions.csv.gz" and not (hd / f.name).exists():
            os.symlink(f, hd / f.name)
    print(f"{out}: size {s:.3f}, alpha {alpha:.3f}; p0 mean {d.p0.mean():.3f}; hurdle mean vs expected, max rel. error {err:.1e}")


if __name__ == "__main__":
    main()
