"""MapBiomas Alerta mining polygons, downloaded once, for the distance-weighted mining inputs.

    python pipeline/pull_alerta_mining_polygons.py   ->  <out_dir>/alerta_mining_polygons.gpkg
        (geometry, VPRESSAO, AREAHA, det = detection date, pub = publication date)

All alerts whose cause (VPRESSAO) is mining: "ilegal_mining" (illegal) or "mining" (legal), from the uploaded
Alerta asset (alerta.asset). pipeline/mining_features.py uses the illegal ones.
"""
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import shape

from common import ee_init, load_config


def main():
    cfg = load_config(); c = cfg["alerta"]
    ee = ee_init(cfg)
    fc = (ee.FeatureCollection(c["asset"]).filter(ee.Filter.inList("VPRESSAO", ["ilegal_mining", "mining"]))
          .select([c["date_property"], "DTPUBLI", "VPRESSAO", "AREAHA"]))
    n = fc.size().getInfo()
    lst = fc.toList(n); rows = []
    for i in range(0, n, 1000):
        for f in lst.slice(i, min(i + 1000, n)).getInfo():
            rows.append({**f["properties"], "geometry": shape(f["geometry"])})
        print(f"  {min(i + 1000, n):,} of {n:,}", flush=True)
    g = gpd.GeoDataFrame(rows, crs=4326)
    g["det"] = pd.to_datetime(g[c["date_property"]], unit="ms")
    g["pub"] = pd.to_datetime(g["DTPUBLI"], unit="ms")
    g = g.drop(columns=[c["date_property"], "DTPUBLI"])
    out = Path(cfg["out_dir"]) / "alerta_mining_polygons.gpkg"
    g.to_file(out)
    print(f"Wrote {out}: {len(g):,} mining alerts ({(g.VPRESSAO == 'ilegal_mining').sum():,} illegal)")


if __name__ == "__main__":
    main()
