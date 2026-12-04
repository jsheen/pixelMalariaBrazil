"""Garimpo cells from MapBiomas Collection 11 mining, on a coarse grid, for many years in one pass.

    python pipeline/pull_mining_cells.py --years 2002-2023 [--cell 300]
        ->  <out_dir>/mining_cells.csv.gz   (year, lon, lat, garimpo_m2)

Mining is sparse, so instead of summing a large buffer around every locality in Earth Engine, the garimpo pixels
(A = 1 in the ABCC code; exposed and revegetated) are summed into cells of --cell metres and only the cells with
any garimpo are downloaded. Distance-weighted sums and distance rings around each locality are then computed
locally (pipeline/mining_features.py), so any distance costs nothing more.
"""
import argparse
from pathlib import Path

import pandas as pd

from common import ee_init, load_config
from pull_mining import years_arg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", required=True, type=years_arg)
    ap.add_argument("--cell", type=int, default=300, help="cell size in metres (default 300)")
    a = ap.parse_args()
    cfg = load_config(); c = cfg["mining"]
    ee = ee_init(cfg)
    asset = ee.Image(c["asset"])
    region = ee.Geometry.Rectangle([-74.0, -18.1, -43.9, 5.3])          # Legal Amazon bounding box
    proj = ee.Projection("EPSG:4326").atScale(a.cell)
    # garimpo area per cell = share of the cell's 30 m pixels that are garimpo x the cell's area (summing areas
    # with reduceResolution undercounts); all years as bands of one image, sampled once where any year has garimpo
    bands = []
    for y in a.years:
        g = asset.select(c["band_pattern"].format(year=y)).unmask(0).divide(1000).floor().eq(1)
        bands.append(g.reduceResolution(ee.Reducer.mean(), maxPixels=4096).reproject(proj)
                     .multiply(ee.Image.pixelArea()).rename(f"m{y}"))
    img = ee.Image.cat(bands)
    anyg = img.reduce(ee.Reducer.max()).gt(0)
    pts = img.updateMask(anyg).addBands(ee.Image.pixelLonLat()).sample(
        region=region, projection=proj, geometries=True, tileScale=8)
    # an export task (no time limit) to an asset in the Earth Engine project, then read back page by page
    asset_id = f"projects/{cfg['earth_engine']['project']}/assets/mining_cells_{a.years[0]}_{a.years[-1]}"
    try:
        ee.data.getAsset(asset_id)
        print(f"  using the existing export {asset_id}", flush=True)
    except ee.EEException:
        task = ee.batch.Export.table.toAsset(collection=pts, description="mining_cells", assetId=asset_id)
        task.start()
        print(f"  export task started: {asset_id}", flush=True)
        import time
        while task.status()["state"] in ("READY", "RUNNING"):
            time.sleep(30)
        st = task.status()
        if st["state"] != "COMPLETED":
            raise SystemExit(f"Export failed: {st}")
        print("  export done", flush=True)
    fc = ee.FeatureCollection(asset_id)
    n = fc.size().getInfo()
    print(f"  {n:,} cells with garimpo in any year", flush=True)
    lst = fc.toList(n); rows = []
    for i in range(0, n, 4000):
        for f in lst.slice(i, min(i + 4000, n)).getInfo():
            p = f["properties"]
            rows += [(y, p["longitude"], p["latitude"], p[f"m{y}"]) for y in a.years if p.get(f"m{y}", 0) > 0]
        print(f"  {min(i + 4000, n):,} of {n:,}", flush=True)
    df = pd.DataFrame(rows, columns=["year", "lon", "lat", "garimpo_m2"]).round({"lon": 5, "lat": 5, "garimpo_m2": 0})
    out = Path(cfg["out_dir"]) / "mining_cells.csv.gz"
    df.to_csv(out, index=False)
    print(f"Wrote {out}: {len(df):,} cells; garimpo km² by year: " +
          ", ".join(f"{y}: {s / 1e6:.0f}" for y, s in df.groupby("year").garimpo_m2.sum().items()))


if __name__ == "__main__":
    main()
