"""Mining inputs per locality-month: distance-weighted garimpo (annual map) and illegal-mining clearings (Alerta).

    python pipeline/mining_features.py
        ->  <twokm>/mining_features.csv.gz        unique_id, year, month, mine_map_w{2,5,10,25}, mine_alerta_w{2,5,10,25},
                                                  alerta_known    (hold-out / training inputs)
        ->  <out_dir>/mining_realtime_<year>.csv.gz   unique_id, t, u, mine_alerta_w{...}   (as known on the 10th)

Each input is log(1 + hectares), where each piece of mining counts with weight 0.5^(d / s): d is its distance from
the locality's point and s the half-weight distance (2, 5, 10 or 25 km); nothing beyond 50 km counts. INLA uses
the 10 km pair; the transformer all four scales of each.

  mine_map_w*      garimpo area (artisanal mining, legal or illegal) in MapBiomas Collection 11 for the year before
                   (the year Y-1 map is treated as available from January of year Y), from pull_mining_cells.py
  mine_alerta_w*   area of MapBiomas Alerta clearings classified as illegal mining, detected in the 12 months before
                   the month (t-12 .. t-1), from the polygons of pull_alerta_mining_polygons.py
                   (alerta_mining_polygons.gpkg). Hold-out / training: by detection month, like the deforestation
                   inputs. Real time (mining_realtime_<year>): for a plan on the 10th of month t, only clearings
                   published by then, for each of the 25 months the transformer reads (u = t-24 .. t;
                   u = t is also INLA's input for month t).
  alerta_known     1 from 2020 on, the first year whose 12-month window lies wholly within Alerta (which starts in
                   January 2019); before, mine_alerta_w* is 0 (INLA's year effects absorb the difference;
                   the transformer has alerta_known)

Alerta polygons are split into 100 m cells, so each part of a large clearing is weighted by its own distance.
"""
import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
from shapely.geometry import box

from common import load_config, localities

ALERTA_FIRST = 2020                      # first year with a full 12-month Alerta window
SCALES = [2, 5, 10, 25]                  # half-weight distances, km
CUTOFF_KM = 50
CELL_M = 100                             # Alerta polygons are split into cells of this size


def weights(loc_xy, pts_xy, s):
    """Sparse locality x point matrix of 0.5^(d / s km), for points within CUTOFF_KM."""
    tree = cKDTree(pts_xy)
    D = cKDTree(loc_xy).sparse_distance_matrix(tree, CUTOFF_KM * 1000, output_type="coo_matrix")
    w = np.power(0.5, D.data / (s * 1000))
    w[D.data == 0] = 1.0
    return sparse.csr_matrix((w, (D.row, D.col)), shape=(len(loc_xy), len(pts_xy)))


def alerta_cells(g):
    """Alerta polygons (EPSG:5880) -> points every CELL_M m inside each, each carrying its share of the area."""
    out = []
    for k, geom in enumerate(g.geometry):
        a = geom.area
        x0, y0, x1, y1 = geom.bounds
        xs = np.arange(x0 + CELL_M / 2, x1, CELL_M); ys = np.arange(y0 + CELL_M / 2, y1, CELL_M)
        pts = []
        if len(xs) and len(ys) and a > CELL_M ** 2:
            X, Y = np.meshgrid(xs, ys)
            cand = gpd.GeoSeries(gpd.points_from_xy(X.ravel(), Y.ravel()))
            pts = np.column_stack([X.ravel(), Y.ravel()])[cand.within(geom).values]
        if len(pts) == 0:
            p = geom.representative_point(); pts = np.array([[p.x, p.y]])
        out.append(np.column_stack([pts, np.full(len(pts), k), np.full(len(pts), a / 1e4 / len(pts))]))
    return np.vstack(out)                                   # x, y, polygon index, hectares


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", default="2003-2024", help="years of the panel")
    ap.add_argument("--realtime-year", type=int, default=2024)
    a = ap.parse_args()
    cfg = load_config(); out_dir = Path(cfg["out_dir"])
    y0, y1 = map(int, a.years.split("-"))
    twokm = Path("~/pixelMalariaBrazil_secrets/twokm").expanduser()

    L = localities(cfg)
    loc = gpd.GeoSeries(gpd.points_from_xy(L.lon, L.lat), crs=4326).to_crs(5880)
    loc_xy = np.column_stack([loc.x, loc.y]); ids = L.unique_id.values; nL = len(ids)

    # --- annual garimpo map: year Y uses the map of Y-1 ---------------------------------------------------
    cells = pd.read_csv(out_dir / "mining_cells.csv.gz")
    cxy = gpd.GeoSeries(gpd.points_from_xy(cells.lon, cells.lat), crs=4326).to_crs(5880)
    cells["x"], cells["y"] = cxy.x.values, cxy.y.values
    ucell = cells[["x", "y"]].drop_duplicates().reset_index(drop=True); ucell["c"] = np.arange(len(ucell))
    cells = cells.merge(ucell, on=["x", "y"])
    W = {s: weights(loc_xy, ucell[["x", "y"]].values, s) for s in SCALES}
    map_yr = {}
    for y in range(y0, y1 + 1):
        cy = cells[cells.year == min(y - 1, cells.year.max())]
        v = np.zeros(len(ucell)); v[cy.c.values] = cy.garimpo_m2.values / 1e4          # hectares
        map_yr[y] = {s: np.log1p(W[s] @ v) for s in SCALES}
        print(f"  map {y} (from {min(y - 1, cells.year.max())}): localities with garimpo weight > 0.1 ha at 10 km: "
              f"{(map_yr[y][10] > np.log1p(0.1)).sum():,}", flush=True)

    # --- Alerta illegal-mining clearings ---------------------------------------------------------------------
    g = gpd.read_file(out_dir / "alerta_mining_polygons.gpkg")
    g = g[g.VPRESSAO == "ilegal_mining"].to_crs(5880).reset_index(drop=True)
    det = pd.to_datetime(g.det); pub = pd.to_datetime(g.pub)
    g["dm"] = det.dt.year * 12 + det.dt.month - 1                          # detection month index
    g["km"] = ((pub - pd.Timedelta(days=10)).dt.year * 12 + (pub - pd.Timedelta(days=10)).dt.month - 1) + 1  # first plan month
    P = alerta_cells(g)
    pidx = P[:, 2].astype(int); ha = P[:, 3]
    WA = {s: weights(loc_xy, P[:, :2], s) for s in SCALES}
    print(f"  Alerta: {len(g):,} illegal-mining polygons -> {len(P):,} cells of {CELL_M} m", flush=True)
    m_lo = y0 * 12 - 13; m_hi = y1 * 12 + 12                            # month indices needed
    months = np.arange(m_lo, m_hi)

    def by_det(mask):
        """locality x detection month matrix of distance-weighted hectares (for each scale)."""
        dm = g.dm.values[pidx]; keep = mask & (dm >= m_lo) & (dm < m_hi)
        M = sparse.csr_matrix((ha[keep], (np.flatnonzero(keep), dm[keep] - m_lo)), shape=(len(P), len(months)))
        return {s: (WA[s] @ M).toarray() for s in SCALES}

    def roll12(A, t_idx):                       # sum over detection months t-12 .. t-1 (t_idx relative to m_lo)
        c = np.concatenate([np.zeros((A.shape[0], 1)), np.cumsum(A, axis=1)], axis=1)
        return c[:, t_idx] - c[:, t_idx - 12]

    full = by_det(np.ones(len(P), bool))
    rows = []
    for y in range(y0, y1 + 1):
        for mo in range(1, 13):
            t = y * 12 + mo - 1; ti = t - m_lo
            d = {"unique_id": ids, "year": y, "month": mo}
            for s in SCALES:
                d[f"mine_map_w{s}"] = np.round(map_yr[y][s], 4)
                d[f"mine_alerta_w{s}"] = np.round(np.log1p(roll12(full[s], np.array([ti]))[:, 0]) if y >= ALERTA_FIRST else 0.0, 4)
            d["alerta_known"] = int(y >= ALERTA_FIRST)
            rows.append(pd.DataFrame(d))
    F = pd.concat(rows, ignore_index=True)
    f_out = twokm / "mining_features.csv.gz"
    F.to_csv(f_out, index=False)
    print(f"Wrote {f_out}: {len(F):,} locality-months; share with any illegal-mining clearing weight (10 km) by year: " +
          ", ".join(f"{y}: {(F[F.year == y].mine_alerta_w10 > 0).mean():.1%}" for y in range(ALERTA_FIRST, y1 + 1)))

    # --- real time: as known on the 10th of each plan month t, for u = t-24 .. t -------------------------------
    yr = a.realtime_year; out = []
    for mo in range(1, 13):
        t = yr * 12 + mo - 1
        known = by_det(g.km.values[pidx] <= t)
        for u in range(t - 24, t + 1):
            d = {"unique_id": ids, "t": t, "u": u}
            for s in SCALES:
                d[f"mine_alerta_w{s}"] = np.round(np.log1p(roll12(known[s], np.array([u - m_lo]))[:, 0]) if u >= ALERTA_FIRST * 12 else 0.0, 4)
            out.append(pd.DataFrame(d))
    R = pd.concat(out, ignore_index=True)
    r_out = out_dir / f"mining_realtime_{yr}.csv.gz"
    R.to_csv(r_out, index=False, float_format="%.4g")
    last = R[R.u == R.t]
    hind = F[F.year == yr]
    print(f"Wrote {r_out}: as known on each plan date, the 12-month illegal-mining input (10 km) averages "
          f"{np.expm1(last.mine_alerta_w10).mean():.2f} ha against {np.expm1(hind.mine_alerta_w10).mean():.2f} ha in the hold-out inputs")


if __name__ == "__main__":
    main()
