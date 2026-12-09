"""Shared loader for analysis/: monthly cases of the page's localities as a locality x month matrix, cached.

load() -> dict(C [n_loc, n_month] int32 cases, ids, state, mun, lat, lon (true positions), year, month per column)
Cache: results/persistence/cases_monthly.npz (holds counts: results/ stays local).
Boundaries: legal_amazon_gpkg() gives the states and municipalities (shapefile/*.rds converted to GeoPackage).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEC = Path.home() / "pixelMalariaBrazil_secrets"
CACHE = ROOT / "results/persistence/cases_monthly.npz"


def load():
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=False)
        return {k: z[k] for k in z.files}
    s = (ROOT / "app/data/app_data.js").read_text()
    locs = pd.DataFrame(json.loads(s[s.index("{"):s.rindex("}") + 1])["locs"])[["id", "state", "mun", "lat", "lon"]]
    codes = pd.read_csv(SEC / "app_locality_codes.csv", usecols=["code", "unique_id"], dtype=str)
    locs = locs.merge(codes, left_on="id", right_on="code").sort_values("unique_id").reset_index(drop=True)
    m = pd.read_csv(SEC / "twokm/merged.csv", usecols=["year", "month", "unique_id", "cases"], dtype={"unique_id": str})
    m = m[m.unique_id.isin(locs.unique_id) & (m.year <= 2024)]
    ym = sorted(set(zip(m.year, m.month)))
    col = {k: i for i, k in enumerate(ym)}
    row = pd.Series(np.arange(len(locs)), index=locs.unique_id)
    C = np.zeros((len(locs), len(ym)), np.int32)
    np.add.at(C, (row[m.unique_id].to_numpy(), np.array([col[k] for k in zip(m.year, m.month)])), m.cases.to_numpy())
    out = dict(C=C, ids=locs.unique_id.to_numpy().astype(str), state=locs.state.to_numpy().astype(str),
               mun=locs.mun.to_numpy().astype(str), lat=locs.lat.to_numpy(float), lon=locs.lon.to_numpy(float),
               year=np.array([y for y, _ in ym]), month=np.array([mo for _, mo in ym]))
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, **out)
    return out


def legal_amazon_gpkg():
    """(states, municipalities) GeoDataFrames in EPSG:4326. Converted from shapefile/legal_amazon_*.rds with R sf:
    st_write(readRDS(f), gpkg); kept next to the other secrets so nothing new enters the repo."""
    import geopandas as gpd
    d = SEC / "shapefile/legal_amazon"
    return (gpd.read_file(d / "legal_amazon_states.gpkg").to_crs(4326),
            gpd.read_file(d / "legal_amazon_municipalities.gpkg").to_crs(4326))
