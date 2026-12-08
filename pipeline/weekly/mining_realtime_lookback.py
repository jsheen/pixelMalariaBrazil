"""The weekly transformer's Alerta illegal-mining inputs as known on each plan day, for every token it reads
(u = t-104 .. t), written sparsely: only where the plan-day value differs from the final (hold-out) one.

    python pipeline/weekly/mining_realtime_lookback.py [--year 2024] [--lookback 104]
        ->  <out_dir>/mining_realtime_lookback_<year>.csv.gz   unique_id, t, u, mine_alerta_w{2,5,10,25}

Same inputs and definitions as pipeline/weekly/mining_features.py (its --lookback writes every locality x t x u,
83 million rows for the transformer's 104 weeks); a locality-week not listed has its final value.
"""
import argparse
import importlib.util
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import sparse

from epiweek import HERE, load_config, localities, week_index, weeks_in_year

_spec = importlib.util.spec_from_file_location("weekly_mining_features", HERE / "mining_features.py")
wmf = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(wmf)
mf, SCALES, WINDOW, widx = wmf.mf, wmf.SCALES, wmf.WINDOW, wmf.widx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--lookback", type=int, default=104)
    a = ap.parse_args()
    cfg = load_config(); out_dir = Path(cfg["out_dir"])
    monthly_out = Path(mf.load_config()["out_dir"])
    off = pd.Timedelta(days=cfg["weekly"]["plan_offset_days"])
    L = localities(cfg)
    loc = gpd.GeoSeries(gpd.points_from_xy(L.lon, L.lat), crs=4326).to_crs(5880)
    loc_xy = np.column_stack([loc.x, loc.y]); ids = L.unique_id.values

    g = gpd.read_file(monthly_out / "alerta_mining_polygons.gpkg")
    g = g[g.VPRESSAO == "ilegal_mining"].to_crs(5880).reset_index(drop=True)
    det = pd.to_datetime(g.det); pub = pd.to_datetime(g.pub)
    g["dw"] = widx(det)
    g["kw"] = np.maximum(np.ceil(((pub - off).dt.normalize() - pd.Timestamp(wmf.WEEK_REF)).dt.days / 7).astype(int).values, g.dw.values)
    P = mf.alerta_cells(g)
    pidx = P[:, 2].astype(int); ha = P[:, 3]
    WA = {s: mf.weights(loc_xy, P[:, :2], s) for s in SCALES}
    yr = a.year
    w_lo = week_index(yr, 1) - WINDOW - a.lookback - 1; w_hi = week_index(yr + 1, 1) + 1
    nW = w_hi - w_lo
    first_known = week_index(wmf.ALERTA_FIRST, 1)

    def by_det(mask):
        dw = g.dw.values[pidx]; keep = mask & (dw >= w_lo) & (dw < w_hi)
        M = sparse.csr_matrix((ha[keep], (np.flatnonzero(keep), dw[keep] - w_lo)), shape=(len(P), nW))
        return {s: (WA[s] @ M).toarray().astype(np.float32) for s in SCALES}

    def rolled(A):                               # column u - w_lo: sum over detection weeks u-52 .. u-1, log1p
        c = np.concatenate([np.zeros((A.shape[0], 1), np.float32), np.cumsum(A, axis=1)], axis=1)
        out = np.zeros_like(A)
        out[:, WINDOW:] = c[:, WINDOW:nW] - c[:, :nW - WINDOW]
        return np.log1p(np.clip(out, 0, None))

    full = {s: rolled(v) for s, v in by_det(np.ones(len(P), bool)).items()}
    rows, n_diff = [], 0
    for w in range(1, weeks_in_year(yr) + 1):
        t = week_index(yr, w)
        known = {s: rolled(v) for s, v in by_det(g.kw.values[pidx] <= t).items()}
        cols = np.arange(t - a.lookback, t + 1) - w_lo
        cols = cols[(cols + w_lo) >= first_known]
        diff = np.zeros((len(ids), len(cols)), bool)
        for s in SCALES:
            diff |= np.abs(known[s][:, cols] - full[s][:, cols]) > 1e-4
        li, ci = np.nonzero(diff)
        if len(li):
            d = {"unique_id": ids[li], "t": t, "u": cols[ci] + w_lo}
            for s in SCALES:
                d[f"mine_alerta_w{s}"] = np.round(known[s][li, cols[ci]], 4)
            rows.append(pd.DataFrame(d)); n_diff += len(li)
        print(f"  {yr}-W{w:02d}: {len(li):,} locality-weeks differ from the final inputs", flush=True)
    R = pd.concat(rows, ignore_index=True)
    fo = out_dir / f"mining_realtime_lookback_{yr}.csv.gz"
    R.to_csv(fo, index=False)
    print(f"Wrote {fo}: {len(R):,} rows (locality x plan week x input week where the plan-day value differs)")


if __name__ == "__main__":
    main()
