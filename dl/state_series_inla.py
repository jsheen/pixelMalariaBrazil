"""State-level time series of the INLA model (case lags + mining, fit to <= 2023): in sample and 2024.

    python dl/state_series_inla.py [--fit results/holdout_2km/train2023/caselags/mining]
    python dl/state_series_inla.py --fit results/weekly/holdout_2km/train2023_fixrho      # weekly
       (in sample: cluster/weekly/run_insample_weekly.sh)

Reads the fit's per-locality predictions: insample_<year>/All_predictions.csv.gz for the training years
(cluster/run_insample_monthly.sh: cluster/predict_holdout.R with INSAMPLE=1, each year's own year effect) and
holdout_<test year>/ for the test year. Expected cases are the hurdle-NB means at the posterior-mean linear predictor
with the fit's size and zero-probability; the 95% intervals of state totals are built as in dl/state_series.py (count
noise given the model, localities independent, too narrow). Writes <fit>/state_series.csv, _intervals.csv and .pdf.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from state_series import hurdle_moments, intervals, plot  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", default=str(ROOT / "results/holdout_2km/train2023/caselags/mining"))
    ap.add_argument("--first", type=int, default=2005)
    ap.add_argument("--label", default="INLA case lags + mining")
    a = ap.parse_args()
    fit = Path(a.fit)
    hp = pd.read_csv(fit / "All_locality_hyperpar.csv")
    get = lambda pat: float(hp.loc[hp.term.str.contains(pat), "0.5quant"].iloc[0])   # noqa: E731
    s = get("^size")
    zinb2 = hp.term.str.contains("alpha").any()           # zeroinflatednbinomial2 (cluster/zinb2): p0 falls with mu
    p0 = None if zinb2 else get("zero-probability")
    alpha = get("alpha") if zinb2 else None
    test = max(int(p.name.split("_")[1]) for p in fit.glob("holdout_*"))
    files = [fit / f"insample_{y}/All_predictions.csv.gz" for y in range(a.first, test)] + [fit / f"holdout_{test}/All_predictions.csv.gz"]
    miss = [str(f) for f in files if not f.exists()]
    if miss:
        raise SystemExit("Missing (run cluster/run_insample_monthly.sh and copy insample_* here):\n  " + "\n  ".join(miss))
    out = []
    for f in files:
        per = "week" if "week" in pd.read_csv(f, nrows=1).columns else "month"
        x = pd.read_csv(f, usecols=["state_name", "year", per, "cases", "eta"]).rename(columns={per: "period"})
        mu = np.exp(x.eta.to_numpy())
        if zinb2:                                           # 0 with prob p0, else NB(mu, s) (zeros possible)
            keep = (mu / (1 + mu)) ** alpha
            mean = keep * mu
            var = keep * (mu + mu ** 2 / s + mu ** 2) - mean ** 2
        else:
            mean, var = hurdle_moments(mu, p0, s)
        df = pd.DataFrame({"state": x.state_name, "year": x.year, "period": x.period, "observed": x.cases.astype(float),
                           "predicted": mean, "var": var})
        out.append(df.groupby(["state", "year", "period"], as_index=False).sum())
        print(f"  {f.parent.name}: observed {df.observed.sum():,.0f}, predicted {df.predicted.sum():,.0f}", flush=True)
    d = pd.concat(out)
    tot = d.groupby(["year", "period"], as_index=False)[["observed", "predicted", "var"]].sum().assign(state="All states")
    d = pd.concat([tot, d], ignore_index=True).replace({"state": {"Amazônas": "Amazonas"}})
    d["sample"] = np.where(d.year >= test, "out of sample", "in sample")
    d.to_csv(fit / "state_series.csv", index=False, float_format="%.6g")
    d = intervals(d)
    d.drop(columns="var").to_csv(fit / "state_series_intervals.csv", index=False, float_format="%.6g")
    plot(d, {"train_end": test - 1}, fit / "state_series.pdf", label=a.label)
    print(f"Wrote {fit / 'state_series.pdf'}")


if __name__ == "__main__":
    main()
