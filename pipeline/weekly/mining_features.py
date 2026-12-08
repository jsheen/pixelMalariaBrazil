"""Mining inputs per locality-WEEK (weekly copy of pipeline/mining_features.py): distance-weighted garimpo
(annual map) and illegal-mining clearings (Alerta).

    python pipeline/weekly/mining_features.py [--years 2004-2024] [--realtime-year 2024] [--lookback 0]
        ->  <twokm_weekly>/mining_features.csv.gz          unique_id, year, week, mine_map_w{2,5,10,25},
                                                           mine_alerta_w{2,5,10,25}, alerta_known
        ->  <out_dir>/mining_realtime_<year>.csv.gz        unique_id, t, u, mine_alerta_w{...}  (as known on each plan day)

Same weights as the monthly version: log(1 + hectares), each piece of mining weighted 0.5^(d / s) for half-weight
distances s = 2, 5, 10, 25 km, nothing beyond 50 km.

  mine_map_w*      garimpo area in MapBiomas Collection 11 for the year before the epi year (pull_mining_cells.py)
  mine_alerta_w*   Alerta illegal-mining clearings detected in the 52 weeks before the week (t-52 .. t-1), from
                   alerta_mining_polygons.gpkg (pull_alerta_mining_polygons.py). Real time: for a plan on week t's
                   plan day (Sunday + weekly.plan_offset_days), only clearings published by then, for u = t-lookback .. t
                   (lookback 0 = INLA's input only; set it to the transformer's window once the weekly model is set).
  alerta_known     1 from epi year 2020 on (first year whose 52-week window lies within Alerta); before, 0.
t and u are global week indices (weeks since Sunday 2 January 2000).
"""
import argparse
import importlib.util
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import sparse

from epiweek import HERE, WEEK_REF, load_config, localities, week_index, weeks_in_year

_spec = importlib.util.spec_from_file_location("monthly_mining_features", HERE.parent / "mining_features.py")
mf = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(mf)       # weights(), alerta_cells()
SCALES, WINDOW = mf.SCALES, 52
ALERTA_FIRST = 2020


def widx(ts):
    """pandas datetimes -> global week index."""
    return ((ts.dt.normalize() - pd.Timestamp(WEEK_REF)).dt.days // 7).values


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", default="2004-2024", help="epi years of the panel")
    ap.add_argument("--realtime-year", type=int, default=2024)
    ap.add_argument("--lookback", type=int, default=0, help="real time: weeks u = t-lookback .. t")
    a = ap.parse_args()
    cfg = load_config(); out_dir = Path(cfg["out_dir"]); out_dir.mkdir(parents=True, exist_ok=True)
    monthly_out = Path(mf.load_config()["out_dir"])          # mining_cells / polygons pulled by the monthly scripts
    y0, y1 = map(int, a.years.split("-"))
    twokm = Path(cfg["history"]).parent; twokm.mkdir(parents=True, exist_ok=True)
    off = pd.Timedelta(days=cfg["weekly"]["plan_offset_days"])

    L = localities(cfg)
    loc = gpd.GeoSeries(gpd.points_from_xy(L.lon, L.lat), crs=4326).to_crs(5880)
    loc_xy = np.column_stack([loc.x, loc.y]); ids = L.unique_id.values

    # --- annual garimpo map: epi year Y uses the map of Y-1 ------------------------------------------------
    cells = pd.read_csv(monthly_out / "mining_cells.csv.gz")
    cxy = gpd.GeoSeries(gpd.points_from_xy(cells.lon, cells.lat), crs=4326).to_crs(5880)
    cells["x"], cells["y"] = cxy.x.values, cxy.y.values
    ucell = cells[["x", "y"]].drop_duplicates().reset_index(drop=True); ucell["c"] = np.arange(len(ucell))
    cells = cells.merge(ucell, on=["x", "y"])
    W = {s: mf.weights(loc_xy, ucell[["x", "y"]].values, s) for s in SCALES}
    map_yr = {}
    for y in range(y0, y1 + 1):
        cy = cells[cells.year == min(y - 1, cells.year.max())]
        v = np.zeros(len(ucell)); v[cy.c.values] = cy.garimpo_m2.values / 1e4
        map_yr[y] = {s: np.log1p(W[s] @ v) for s in SCALES}

    # --- Alerta illegal-mining clearings, by detection week ---------------------------------------------------
    g = gpd.read_file(monthly_out / "alerta_mining_polygons.gpkg")
    g = g[g.VPRESSAO == "ilegal_mining"].to_crs(5880).reset_index(drop=True)
    det = pd.to_datetime(g.det); pub = pd.to_datetime(g.pub)
    g["dw"] = widx(det)
    g["kw"] = np.maximum(np.ceil(((pub - off).dt.normalize() - pd.Timestamp(WEEK_REF)).dt.days / 7).astype(int).values, g.dw.values)
    P = mf.alerta_cells(g)
    pidx = P[:, 2].astype(int); ha = P[:, 3]
    WA = {s: mf.weights(loc_xy, P[:, :2], s) for s in SCALES}
    print(f"  Alerta: {len(g):,} illegal-mining polygons -> {len(P):,} cells", flush=True)
    w_lo = week_index(y0, 1) - WINDOW - a.lookback - 1; w_hi = week_index(y1 + 1, 1) + 1
    nW = w_hi - w_lo

    def by_det(mask):
        dw = g.dw.values[pidx]; keep = mask & (dw >= w_lo) & (dw < w_hi)
        M = sparse.csr_matrix((ha[keep], (np.flatnonzero(keep), dw[keep] - w_lo)), shape=(len(P), nW))
        return {s: (WA[s] @ M).toarray() for s in SCALES}

    def roll(A, t_rel):                          # sum over detection weeks t-52 .. t-1
        c = np.concatenate([np.zeros((A.shape[0], 1)), np.cumsum(A, axis=1)], axis=1)
        return c[:, t_rel] - c[:, t_rel - WINDOW]

    full = by_det(np.ones(len(P), bool))
    first_known = week_index(ALERTA_FIRST, 1)
    rows = []
    for y in range(y0, y1 + 1):
        for w in range(1, weeks_in_year(y) + 1):
            t = week_index(y, w)
            d = {"unique_id": ids, "year": y, "week": w}
            for s in SCALES:
                d[f"mine_map_w{s}"] = np.round(map_yr[y][s], 4)
                d[f"mine_alerta_w{s}"] = np.round(np.log1p(roll(full[s], t - w_lo)) if t >= first_known else 0.0, 4)
            d["alerta_known"] = int(t >= first_known)
            rows.append(pd.DataFrame(d))
    F = pd.concat(rows, ignore_index=True)
    f_out = twokm / "mining_features.csv.gz"
    F.to_csv(f_out, index=False)
    print(f"Wrote {f_out}: {len(F):,} locality-weeks")

    # --- real time: as known on each plan day of the year -----------------------------------------------------
    yr = a.realtime_year; out = []
    for w in range(1, weeks_in_year(yr) + 1):
        t = week_index(yr, w)
        known = by_det(g.kw.values[pidx] <= t)
        for u in range(t - a.lookback, t + 1):
            d = {"unique_id": ids, "t": t, "u": u}
            for s in SCALES:
                d[f"mine_alerta_w{s}"] = np.round(np.log1p(roll(known[s], u - w_lo)) if u >= first_known else 0.0, 4)
            out.append(pd.DataFrame(d))
    R = pd.concat(out, ignore_index=True)
    r_out = out_dir / f"mining_realtime_{yr}.csv.gz"
    R.to_csv(r_out, index=False, float_format="%.4g")
    last = R[R.u == R.t]; hind = F[F.year == yr]
    print(f"Wrote {r_out}: as known on each plan day, the 52-week illegal-mining input (10 km) averages "
          f"{np.expm1(last.mine_alerta_w10).mean():.2f} ha against {np.expm1(hind.mine_alerta_w10).mean():.2f} ha in the hold-out inputs")


if __name__ == "__main__":
    main()
