"""Neighbour inputs as known on each plan day of the app year, for the real-time runs of the + neighbours models.

    python pipeline/neighbours/neighbour_features_realtime.py            # monthly -> SECRETS/realtime/neighbour_features_realtime_2024.npz
    python pipeline/neighbours/neighbour_features_realtime.py --weekly   # 4-week windows -> SECRETS/realtime_weekly/neighbour_features_realtime_2024_4wk.npz

Same definitions as neighbour_features.py (S = cases of the localities within 10 km; nb10_log_lag1 = log1p(S summed
over the last k periods), nb10_change = that minus the same for the k periods before; monthly k = 1, weekly k = 4),
but for the prediction of period t the counts are those entered by its plan day: the as-known tables the real-time
scripts already write (app/prepare_realtime_data.R -> transformer_inputs_<yr>.csv.gz, months t-12..t-1;
app/weekly/prepare_realtime_weekly.R -> transformer_cases_<yr>.csv.gz, weeks t-26..t-1), in two versions: as
entered (cases_rep) and with the nowcast (cases_nc). Older periods, and the few neighbours outside the app's
localities, use the final counts (nearly all entered by then).
Stored for the rows r = t - H .. t (H = the as-known span): earlier rows of the transformer's history depend only on
final counts and equal the hold-out panel's values. Arrays [variant (rep, nc), target, locality, row offset, feature
(nb10_log_lag1, nb10_change)], float16; offset j is row r = t - H + j. Derived from case counts: keep with the secrets.
"""
import argparse
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline/weekly"))
from epiweek import week_start  # noqa: E402

SEC = Path.home() / "pixelMalariaBrazil_secrets"
YEAR = 2024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weekly", action="store_true")
    a = ap.parse_args()
    per, k, H = ("week", 4, 26) if a.weekly else ("month", 1, 12)
    ids = pd.read_csv(SEC / "app_locality_codes.csv", usecols=["unique_id"], dtype=str).unique_id.to_numpy()
    m = pd.read_csv(SEC / ("twokm_weekly/merged.csv.gz" if a.weekly else "twokm/merged.csv"),
                    usecols=["unique_id", "year", per, "cases"], dtype={"unique_id": str})
    if a.weekly:
        ref = dt.date(2000, 1, 2)
        yw = m[["year", "week"]].drop_duplicates()
        yw["g"] = [(week_start(y, w) - ref).days // 7 for y, w in zip(yw.year, yw.week)]
        m = m.merge(yw, on=["year", "week"])
    else:
        m["g"] = m.year * 12 + m.month
    allid = np.union1d(ids, m.unique_id.unique())
    li = pd.Series(np.arange(len(allid)), index=allid)
    g0 = int(m.g.min()); G = int(m.g.max()) - g0 + 1
    C = np.zeros((len(allid), G), np.float32)
    np.add.at(C, (li[m.unique_id].to_numpy(), (m.g - g0).to_numpy()), m.cases.to_numpy(np.float32))
    del m
    p = pd.read_csv(SEC / "neighbour_pairs_10km.csv", dtype={"unique_id": str, "neighbour_id": str})
    p = p[p.unique_id.isin(li.index) & p.neighbour_id.isin(li.index)]
    A = sp.csr_matrix((np.ones(len(p), np.float32), (li[p.unique_id].to_numpy(), li[p.neighbour_id].to_numpy())),
                      shape=(len(allid), len(allid)))
    src = SEC / ("realtime_weekly/transformer_cases_2024.csv.gz" if a.weekly else "realtime/transformer_inputs_2024.csv.gz")
    kn = pd.read_csv(src, usecols=["unique_id", "t", "u", "cases_rep", "cases_nc"], dtype={"unique_id": str})
    kn = kn[(kn.t - kn.u <= H) & (kn.u < kn.t)].dropna(subset=["cases_rep"])
    TS = np.sort(kn.t.unique())
    rows_app = li[ids].to_numpy()
    out = np.full((2, len(TS), len(ids), H + 1, 2), np.nan, np.float16)
    lo = H + 2 * k                                            # periods t - lo .. t - 1 feed rows t - H .. t
    for j, t in enumerate(TS):
        kt = kn[kn.t == t]
        r_ = li[kt.unique_id].to_numpy(); c_ = (kt.u - (t - lo)).to_numpy()
        for v, col in enumerate(("cases_rep", "cases_nc")):
            W = C[:, t - lo - g0:t - g0].copy()               # final counts, periods t-lo .. t-1
            W[r_, c_] = kt[col].to_numpy(np.float32)          # as known on the plan day
            S = np.asarray(A @ W)[rows_app].astype(np.float64)
            cs = np.concatenate([np.zeros((len(ids), 1)), np.cumsum(S, 1)], 1)   # cs[:, i] = sum of periods < t-lo+i
            for o in range(H + 1):                            # row r = t - H + o; period index of r = lo - H + o
                ir = lo - H + o
                l1 = np.log1p(cs[:, ir] - cs[:, ir - k]); l2 = np.log1p(cs[:, ir - k] - cs[:, ir - 2 * k])
                out[v, j, :, o, 0] = l1; out[v, j, :, o, 1] = l1 - l2
        print(f"  {per} t={t}: done", end="\r", flush=True)
    f = SEC / ("realtime_weekly/neighbour_features_realtime_2024_4wk.npz" if a.weekly else
               "realtime/neighbour_features_realtime_2024.npz")
    np.savez_compressed(f, ids=ids.astype(str), t=TS, H=H, feats=np.array(["nb10_log_lag1", "nb10_change"]),
                        variants=np.array(["rep", "nc"]), x=out)
    # check: the target row with final counts would match neighbour_features.py; report how much real time lowers it
    fin = out[1, :, :, H, 0].astype(float); rep = out[0, :, :, H, 0].astype(float)
    print(f"\nWrote {f}: {len(TS)} targets x {len(ids):,} localities x {H + 1} rows; "
          f"target-row nb10_log_lag1 mean, as entered {np.nanmean(rep):.3f}, with nowcast {np.nanmean(fin):.3f}")


if __name__ == "__main__":
    main()
