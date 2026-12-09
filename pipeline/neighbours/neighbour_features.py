"""Neighbour inputs: cases in the localities within 10 km, last period, and their change.

    python pipeline/neighbours/neighbour_features.py            # monthly -> SECRETS/twokm/neighbour_features_10km.csv.gz
    python pipeline/neighbours/neighbour_features.py --weekly   # weekly, 4-week windows -> SECRETS/twokm_weekly/neighbour_features_10km_4wk.csv.gz
For each locality and period t (the row the models predict), with S(t) = total cases of its neighbours within 10 km
(neighbour_pairs.py) in period t:
    nb10_log_lag1 = log(1 + S(t-1))                        cases nearby last month (week)
    nb10_change   = log(1 + S(t-1)) - log(1 + S(t-2))      their recent rise or fall
With --window k the periods are summed in blocks of k (weekly k = 4: about a month, the time scale of the clustering):
    nb10_log_lag1 = log(1 + cases nearby in periods t-1 .. t-k),  nb10_change = that minus the same for t-k-1 .. t-2k
(same column names, so the models' scripts read either file). Like the models' own case lags, these use the final (not real-time) counts. Missing periods count as 0 cases; the
first two periods of the series are NaN. Analysis behind it: analysis/spread_tests.py (clustering within ~10 km).
Holds no case counts itself but is derived from them: keep with the secrets.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEC = Path.home() / "pixelMalariaBrazil_secrets"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weekly", action="store_true")
    ap.add_argument("--window", type=int, default=None,
                    help="periods summed per block; default 1 month, or 4 weeks (about a month) with --weekly")
    a = ap.parse_args()
    per = "week" if a.weekly else "month"
    a.window = a.window or (4 if a.weekly else 1)
    src = SEC / ("twokm_weekly/merged.csv.gz" if a.weekly else "twokm/merged.csv")
    out = SEC / ("twokm_weekly" if a.weekly else "twokm") / f"neighbour_features_10km{'' if a.window == 1 else f'_{a.window}wk' if a.weekly else f'_{a.window}mo'}.csv.gz"
    m = pd.read_csv(src, usecols=["unique_id", "year", per, "cases"], dtype={"unique_id": str})
    ids = np.sort(m.unique_id.unique())
    tt = m[["year", per]].drop_duplicates().sort_values(["year", per]).reset_index(drop=True)
    tkey = pd.Series(np.arange(len(tt)), index=pd.MultiIndex.from_frame(tt))
    li = pd.Series(np.arange(len(ids)), index=ids)
    C = np.zeros((len(ids), len(tt)), np.float32)
    np.add.at(C, (li[m.unique_id].to_numpy(), tkey[pd.MultiIndex.from_frame(m[["year", per]])].to_numpy()),
              m.cases.to_numpy(np.float32))
    del m
    p = pd.read_csv(SEC / "neighbour_pairs_10km.csv", dtype={"unique_id": str, "neighbour_id": str})
    p = p[p.unique_id.isin(li.index) & p.neighbour_id.isin(li.index)]
    a_, b_ = li[p.unique_id].to_numpy(), li[p.neighbour_id].to_numpy()
    o = np.argsort(a_, kind="stable"); a_, b_ = a_[o], b_[o]
    S = np.zeros_like(C)
    step = 40000
    for s in range(0, len(a_), step):                       # S[a] += C[b], summed within each chunk by reduceat
        aa, bb = a_[s:s + step], b_[s:s + step]
        start = np.r_[0, np.flatnonzero(np.diff(aa)) + 1]
        S[aa[start]] += np.add.reduceat(C[bb], start, axis=0)
    k = a.window
    cs = np.concatenate([np.zeros((S.shape[0], 1), np.float64), np.cumsum(S, 1, dtype=np.float64)], 1)
    T_ = S.shape[1]
    lag1 = np.full(S.shape, np.nan, np.float32); lag2 = np.full(S.shape, np.nan, np.float32)
    t = np.arange(k, T_)                         # block t-k .. t-1 = cs[t] - cs[t-k]
    lag1[:, t] = np.log1p(cs[:, t] - cs[:, t - k])
    t = np.arange(2 * k, T_)                     # block t-2k .. t-k-1
    lag2[:, t] = np.log1p(cs[:, t - k] - cs[:, t - 2 * k])
    n, T = S.shape
    df = pd.DataFrame({"unique_id": np.repeat(ids, T), "year": np.tile(tt.year.to_numpy(), n),
                       per: np.tile(tt[per].to_numpy(), n),
                       "nb10_log_lag1": lag1.ravel().round(4), "nb10_change": (lag1 - lag2).ravel().round(4)})
    df.to_csv(out, index=False, compression="gzip")
    has = np.bincount(a_, minlength=n) > 0
    print(f"Wrote {out}: {n:,} localities x {T} {per}s; {has.mean():.0%} have a neighbour within 10 km; "
          f"mean nb10_log_lag1 {np.nanmean(lag1):.3f}")


if __name__ == "__main__":
    main()
