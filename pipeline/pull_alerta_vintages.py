"""MapBiomas Alerta deforestation per 2 km locality buffer by detection month AND by when it became known.

    python pipeline/pull_alerta_vintages.py [--from 2019-01] [--to 2024-12]
        ->  <out_dir>/alerta_vintages.csv  (unique_id, det_month, known_from, defo_type, deforestation_m2)

For back-testing "as known at the time": `known_from` is the first planning month whose 10th falls on or after
the alert's publication date (DTPUBLI), so deforestation detected in month d counts at planning month P only if
known_from <= P. Months are YYYY-MM. Same pixel method as the original export (Monthly_Alerta_PrimSec_*): alerts
rasterised at 30 m, earliest detection wins on overlap, pixels typed by the MapBiomas deforestation /
secondary-vegetation map of the year before detection (2 -> primary, 3 or 5 -> secondary, else other).
Uses the uploaded asset (alerta.asset), which has DATADETEC and DTPUBLI in ms since epoch.
"""
import argparse
from pathlib import Path

import pandas as pd

from common import ee_init, load_config, localities

TYPES = {1: "primary", 2: "secondary", 3: "other"}
BASE_YEAR = 2019                      # month index 0 = January 2019 (MapBiomas Alerta starts in 2019)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="start", default="2019-01")
    ap.add_argument("--to", dest="end", default="2024-12")
    args = ap.parse_args()
    cfg = load_config(); c = cfg["alerta"]
    ee = ee_init(cfg)
    y0, m0 = map(int, args.start.split("-")); y1, m1 = map(int, args.end.split("-"))

    def midx(d):                       # ee.Date -> months since January BASE_YEAR
        return d.get("year").subtract(BASE_YEAR).multiply(12).add(d.get("month")).subtract(1)

    alerts = (ee.FeatureCollection(c["asset"])
              .filter(ee.Filter.gte(c["date_property"], ee.Date.fromYMD(y0, m0, 1).millis()))
              .filter(ee.Filter.lt(c["date_property"], ee.Date.fromYMD(y1, m1, 1).advance(1, "month").millis())))

    def code(f):
        det = midx(ee.Date(f.get(c["date_property"])))
        known = midx(ee.Date(f.get("DTPUBLI")).advance(-10, "day")).add(1)   # first 10th on/after publication
        return f.set("code", det.multiply(1000).add(known))
    code_img = alerts.map(code).reduceToImage(["code"], ee.Reducer.min()).int()   # earliest detection wins

    det_year = code_img.divide(1000).floor().divide(12).floor().add(BASE_YEAR)
    sv = ee.Image(c["secondary_asset"]).unmask(0)
    prior = ee.Image(0)
    for yr in range(max(y0, BASE_YEAR), y1 + 1):
        prior = prior.where(det_year.eq(yr), sv.select(f"classification_{min(yr - 1, c['last_sv_year'])}"))
    veg = ee.Image(3).where(prior.eq(2), 1).where(prior.eq(3).Or(prior.eq(5)), 2)
    full = code_img.multiply(10).add(veg).int().rename("code")

    locs = localities(cfg).sort_values("lon").reset_index(drop=True)
    n, r = cfg["earth_engine"]["batch_size"], cfg["buffer_km"] * 1000
    rows = []
    for k, i in enumerate(range(0, len(locs), n), start=1):
        part = locs.iloc[i:i + n]
        fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(x), float(y)]).buffer(r), {"unique_id": u})
                                   for u, x, y in zip(part["unique_id"], part["lon"], part["lat"])])
        out = full.reduceRegions(collection=fc, reducer=ee.Reducer.frequencyHistogram(),
                                 scale=c["scale_m"], tileScale=c.get("tile_scale", 2)).getInfo()
        for f in out["features"]:
            for key, cnt in (f["properties"].get("histogram") or {}).items():
                v = int(float(key)); typ = v % 10; det = (v // 10) // 1000; known = (v // 10) % 1000
                rows.append((f["properties"]["unique_id"], det, known, TYPES[typ], cnt * 900))
        print(f"  batch {k}: {min(i + n, len(locs)):,} of {len(locs):,} localities ({len(rows):,} rows)", flush=True)

    lab = lambda k: f"{BASE_YEAR + k // 12:04d}-{k % 12 + 1:02d}"
    df = pd.DataFrame(rows, columns=["unique_id", "det", "known", "defo_type", "deforestation_m2"])
    df["det_month"] = df.det.map(lab); df["known_from"] = df.known.map(lab)
    df = df[["unique_id", "det_month", "known_from", "defo_type", "deforestation_m2"]]
    out = Path(cfg["out_dir"]) / "alerta_vintages.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    lag = (pd.to_datetime(df.known_from) - pd.to_datetime(df.det_month)).dt.days / 30.44
    print(f"Wrote {out}: {len(df):,} rows; months from detection to being known: "
          f"median {lag.median():.1f}, 90th pct {lag.quantile(.9):.1f} (area-unweighted)")


if __name__ == "__main__":
    main()
