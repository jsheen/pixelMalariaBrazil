"""Yearly layers per 2 km locality buffer: forest edge, forest area (MapBiomas) and population (LandScan).

    python pipeline/pull_yearly.py --year 2025 [--only edge,forest,population]
        ->  <out_dir>/yearly_<year>.csv   (unique_id, year, edge_ha, forest_area_ha, population)

Same methods as the Earth Engine exports the model's data came from (2 km buffers despite "7km" in the names):
  edge_ha        Forest_Edge_*: MapBiomas class 3 pixels with non-forest within 3 pixels (90 m; circular kernel,
                 focal_min), pixel area summed at 30 m; buffer error 30 m
  forest_area_ha MapBiomas_Forest_*: classes 3, 4, 5, 6, 49, pixel area summed at 30 m; buffer error 30 m
  population     Buffer*_LandScan_*: LandScan Global (sat-io community catalogue) band b1, sum over the buffer on the
                 native grid (cells weighted by overlap)
MapBiomas: the collection set in config (yearly.mapbiomas_collection) must contain the year; a new year normally
arrives with a new collection, which also revises past years, so check the new collection against the history
before mixing them. LandScan: each year is released the following year.
build_month.R uses <out_dir>/yearly_<year>.csv when present instead of carrying the last year forward.
"""
import argparse
from pathlib import Path

import pandas as pd

from common import ee_init, load_config, localities

FOREST_CLASSES = [3, 4, 5, 6, 49]


def reduce(ee, img, cfg, locs, reducer, max_error, label, **kw):
    n, r = cfg["earth_engine"]["batch_size"], cfg["buffer_km"] * 1000
    rows = []
    for k, i in enumerate(range(0, len(locs), n), start=1):
        part = locs.iloc[i:i + n]
        fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(x), float(y)]).buffer(r, max_error), {"unique_id": u})
                                   for u, x, y in zip(part["unique_id"], part["lon"], part["lat"])])
        out = img.reduceRegions(collection=fc, reducer=reducer, **kw).getInfo()
        rows += [f["properties"] for f in out["features"]]
        print(f"  {label}: batch {k} ({len(rows):,} of {len(locs):,})", flush=True)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", required=True, type=int)
    ap.add_argument("--only", default="edge,forest,population")
    args = ap.parse_args()
    cfg = load_config(); c = cfg["yearly"]; want = set(args.only.split(","))
    ee = ee_init(cfg)
    locs = localities(cfg)
    out = locs[["unique_id"]].assign(year=args.year)

    if want & {"edge", "forest"}:
        col = (ee.ImageCollection(c["mapbiomas_lulc"]).filter(ee.Filter.eq("collection_id", float(c["mapbiomas_collection"])))
                 .filter(ee.Filter.eq("year", args.year)))
        if col.size().getInfo() == 0:
            raise SystemExit(f"MapBiomas collection {c['mapbiomas_collection']} has no {args.year} map: "
                             "wait for the next collection and set yearly.mapbiomas_collection.")
        lulc = ee.Image(col.first()).select("classification")
        ha = ee.Image.pixelArea().divide(10000)
        bands = []
        if "edge" in want:
            forest3 = lulc.eq(3)
            interior = forest3.focal_min(kernel=ee.Kernel.circle(radius=3, units="pixels"), iterations=1)
            bands.append(forest3.subtract(interior).gt(0).multiply(ha).rename("edge_ha"))
        if "forest" in want:
            isf = lulc.eq(FOREST_CLASSES[0])
            for k in FOREST_CLASSES[1:]:
                isf = isf.Or(lulc.eq(k))
            bands.append(isf.multiply(ha).rename("forest_area_ha"))
        img = ee.Image.cat(bands)
        df = reduce(ee, img, cfg, locs, ee.Reducer.sum(), 30, "MapBiomas", scale=30, tileScale=4)
        if len(bands) == 1:                                     # a single band comes back as "sum"
            df = df.rename(columns={"sum": bands[0].bandNames().getInfo()[0]})
        out = out.merge(df.drop(columns=[x for x in df.columns if x not in ("unique_id", "edge_ha", "forest_area_ha")]),
                        on="unique_id", how="left")

    if "population" in want:
        ls = ee.ImageCollection(c["landscan"]).select("b1")
        proj = ee.Image(ls.first()).projection()
        start = ee.Date.fromYMD(args.year, 1, 1)
        yc = ls.filterDate(start, start.advance(1, "year"))
        if yc.size().getInfo() == 0:
            raise SystemExit(f"LandScan has no {args.year} image yet.")
        pop = ee.Image(yc.first()).setDefaultProjection(proj).rename("population")
        df = reduce(ee, pop, cfg, locs, ee.Reducer.sum(), 1, "LandScan", crs=proj, tileScale=4)
        out = out.merge(df.rename(columns={"sum": "population"})[["unique_id", "population"]], on="unique_id", how="left")

    f = Path(cfg["out_dir"]) / f"yearly_{args.year}.csv"
    if f.exists():                                              # keep layers pulled earlier for the same year
        old = pd.read_csv(f, dtype={"unique_id": str})
        keep = [x for x in old.columns if x not in out.columns]
        out = out.merge(old[["unique_id"] + keep], on="unique_id", how="left")
    Path(cfg["out_dir"]).mkdir(parents=True, exist_ok=True)
    out.to_csv(f, index=False)
    print(f"Wrote {f}: " + ", ".join(f"{k} total {out[k].sum():,.0f}" for k in ("edge_ha", "forest_area_ha", "population") if k in out))


if __name__ == "__main__":
    main()
