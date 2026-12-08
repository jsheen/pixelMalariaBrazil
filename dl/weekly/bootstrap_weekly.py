"""Bootstrap intervals for the weekly hold-out comparison (weekly copy of dl/bootstrap_compare.py).

    python dl/weekly/bootstrap_weekly.py --inla results/weekly/holdout_2km/train2023_fixrho/holdout_2024 \
                                         --dl results/weekly/dl/train2023_mining/holdout_2024 [--reps 2000]
    python dl/weekly/bootstrap_weekly.py --inla results/weekly/holdout_2km/train2023_fixrho/holdout_2024 \
        --realtime ~/pixelMalariaBrazil_secrets/realtime_weekly/inla_realtime_2024.csv.gz \
        --dl-realtime results/weekly/dl/train2023_mining/realtime_2024/All_predictions.csv.gz

Real time (--realtime): inputs as known on each plan day (the week's Monday) with and without the nowcast,
scored on the cases notified from the plan day to the day before the next one (app/weekly/prepare_realtime_weekly.R,
dl/weekly/predict_realtime_weekly.py); written to results/weekly/bootstrap_realtime_<year>.csv.

Runs dl/bootstrap_compare.py's resampling unchanged (municipalities with replacement, all of a municipality's
localities and weeks together; paired differences; fixed tie-breaking), on locality-weeks: each epi week the top
X% of the resampled localities by each rule are visited. Rules: INLA, transformer, cases last week (final counts).
Writes summary numbers only, default results/weekly/bootstrap_<year>.csv, in bootstrap_compare.py's format.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bootstrap_compare as B                       # noqa: E402  dl/bootstrap_compare.py

KEY = ["unique_id", "year", "week"]
RULES = ("INLA (case lags + mining)", "Transformer (mining)", "Cases last week")
B.PAIRS = [(RULES[1], RULES[0]), (RULES[1], RULES[2]), (RULES[0], RULES[2])]


def setup_weekly(a):
    inla = pd.read_csv(Path(a.inla) / "All_predictions.csv.gz", dtype={"unique_id": str})
    dl = pd.read_csv(Path(a.dl) / "All_predictions.csv.gz", dtype={"unique_id": str})
    d = inla[KEY + ["cases", "expected", "eta"]].merge(
        dl[KEY + ["cases", "cases_lag1", "expected", "eta", "p0"]], on=KEY, suffixes=("_inla", "_dl"))
    if (d.cases_inla != d.cases_dl).any():
        raise SystemExit("matched rows disagree on observed cases")
    d = d.rename(columns={"cases_inla": "cases"}).sort_values(["year", "week", "unique_id"], ignore_index=True)
    sizes = d.groupby(["year", "week"]).size()
    if sizes.nunique() != 1:
        raise SystemExit("weeks have different sets of localities")
    print(f"{len(d):,} locality-weeks matched ({len(inla):,} INLA, {len(dl):,} transformer)")
    nll_i, nll_d = B.row_nll(d, a.inla, a.dl)
    return dict(d=d, n_months=len(sizes), n_loc=int(sizes.iloc[0]), cases=d.cases.values.astype(float),
                rules={RULES[0]: d.expected_inla.values, RULES[1]: d.expected_dl.values,
                       RULES[2]: d.cases_lag1.values.astype(float)},
                pairs=B.PAIRS, nll={RULES[0]: nll_i, RULES[1]: nll_d},
                expected={RULES[0]: d.expected_inla.values, RULES[1]: d.expected_dl.values})


RT_RULES = ("INLA + nowcast", "Transformer + nowcast", "Last week's cases, as entered", "INLA, no nowcast", "Transformer, no nowcast")
RT_PAIRS = [(RT_RULES[1], RT_RULES[0]), (RT_RULES[1], RT_RULES[2]), (RT_RULES[0], RT_RULES[2]),
            (RT_RULES[0], RT_RULES[3]), (RT_RULES[1], RT_RULES[4])]


def setup_realtime_weekly(a):
    ir = pd.read_csv(Path(a.realtime).expanduser(), dtype={"unique_id": str})
    dl = pd.read_csv(Path(a.dl_realtime).expanduser(), dtype={"unique_id": str})
    d = ir.merge(dl[KEY + ["expected_nc", "expected_rep"]], on=KEY).sort_values(["year", "week", "unique_id"], ignore_index=True)
    sizes = d.groupby(["year", "week"]).size()
    if sizes.nunique() != 1:
        raise SystemExit("weeks have different sets of localities")
    size, p0 = B.hyper(Path(a.inla).parent)
    e_nc = B.hurdle_mean_np(np.exp(d.eta_final + d.d_other + d.d_nc).values, size, p0)
    e_rep = B.hurdle_mean_np(np.exp(d.eta_final + d.d_other + d.d_rep).values, size, p0)
    print(f"Real time: {len(d):,} locality-weeks matched ({len(ir):,} INLA, {len(dl):,} transformer)")
    rules = {RT_RULES[0]: e_nc, RT_RULES[1]: d.expected_nc.values, RT_RULES[2]: d.lag_rep.values.astype(float),
             RT_RULES[3]: e_rep, RT_RULES[4]: d.expected_rep.values}
    return dict(d=d, n_months=len(sizes), n_loc=int(sizes.iloc[0]), cases=d.window_cases.values.astype(float),
                rules=rules, pairs=RT_PAIRS, nll={}, expected={RT_RULES[0]: e_nc, RT_RULES[1]: d.expected_nc.values})


B.setup_hindsight = setup_weekly
B.setup_realtime = setup_realtime_weekly
if __name__ == "__main__":
    if "--out" not in sys.argv:
        sys.argv += ["--out", str(B.ROOT / ("results/weekly/bootstrap_realtime_2024.csv" if "--realtime" in sys.argv
                                            else "results/weekly/bootstrap_2024.csv"))]
    B.main()
