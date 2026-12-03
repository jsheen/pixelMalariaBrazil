"""Primary / secondary deforestation (m²) per 2 km locality buffer from MapBiomas Alerta, for one month.

    python pipeline/pull_alerta.py --month 2025-01   ->  <out_dir>/2025-01/alerta.csv

Same method as the Earth Engine export the model's data came from (Monthly_Alerta_PrimSec_*_batch_*.csv,
read by src/data/0_allocate.R), restricted to one month:
  - alerts detected in the month (DATADETEC, ms since epoch), rasterised; pixels already under an earlier
    alert are left out (in the full export the earliest detection wins on overlap)
  - each alert pixel typed by the MapBiomas deforestation/secondary-vegetation map of the year before the alert
    (classification_<min(year - 1, last_sv_year)>): 2 = primary vegetation -> primary,
    3 or 5 = secondary vegetation -> secondary, anything else -> other
  - 30 m pixel counts x 900 m² inside each buffer
  - localities in batches sorted by longitude (spatially compact)
Writes the original long format (static_id, year, month, time_code, defo_type, deforestation_m2) to
alerta_long.csv, and alerta.csv with one row per locality (primary_m2, secondary_m2, other_m2; 0 if none).

Alerts are validated with a lag: re-pull recent months later, the latest ones grow as validation catches up.
The model was fitted on yearly MapBiomas totals spread over months with these Alerta shares
(src/data/0_allocate.R), not on raw Alerta: check the two against each other on past months before using it.
"""
import argparse
import json

import pandas as pd

from common import ee_init, load_config, localities, month_dir, parse_month, require

TYPES = {1: "primary", 2: "secondary", 3: "other"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--month", required=True, help="YYYY-MM")
    args = ap.parse_args()
    cfg = load_config(); c = cfg["alerta"]
    year, month = parse_month(args.month)
    ee = ee_init(cfg)

    start = ee.Date.fromYMD(year, month, 1)
    all_alerts = ee.FeatureCollection(require(c["asset"], "alerta.asset"))
    if c.get("source", "asset") == "api":
        # this month's polygons from fetch_alerta.py, sent to Earth Engine with the request
        gj = month_dir(cfg, year, month) / "alerta_polygons.geojson"
        if not gj.exists():
            raise SystemExit(f"Missing {gj}: run pipeline/fetch_alerta.py --month {args.month} first.")
        with open(gj) as fh:
            alerts = ee.FeatureCollection(json.load(fh))
    else:
        alerts = (all_alerts.filter(ee.Filter.gte(c["date_property"], start.millis()))
                            .filter(ee.Filter.lt(c["date_property"], start.advance(1, "month").millis())))
    # as in the full export, a pixel counts in the month of its earliest alert: drop pixels already
    # covered by an alert detected earlier (from first_alert_year on). With source: api this checks the
    # uploaded asset only, so overlaps with months fetched since its last upload are not removed.
    earlier = (all_alerts.filter(ee.Filter.gte(c["date_property"], ee.Date.fromYMD(c["first_alert_year"], 1, 1).millis()))
                         .filter(ee.Filter.lt(c["date_property"], start.millis()))
                         .filterBounds(alerts.geometry().bounds()))
    n_alerts = alerts.size().getInfo()
    print(f"  {n_alerts:,} alerts detected in {args.month}")

    # every alert in this run is in the same month, so the time code is a constant
    time_code = year * 100 + month
    paint = lambda fc: fc.map(lambda f: f.set("one", 1)).reduceToImage(["one"], ee.Reducer.min()).gt(0)
    mask = paint(alerts).And(paint(earlier).unmask(0).Not())
    band = f"classification_{min(year - 1, c['last_sv_year'])}"
    prior = ee.Image(c["secondary_asset"]).unmask(0).select(band)
    veg = (ee.Image(3).where(prior.eq(2), 1)
                      .where(prior.eq(3).Or(prior.eq(5)), 2)).updateMask(mask).int().rename("type")

    locs = localities(cfg).sort_values("lon").reset_index(drop=True)
    n, r = cfg["earth_engine"]["batch_size"], cfg["buffer_km"] * 1000
    rows = []
    for k, i in enumerate(range(0, len(locs), n), start=1):
        part = locs.iloc[i:i + n]
        fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(x), float(y)]).buffer(r), {"unique_id": u})
                                   for u, x, y in zip(part["unique_id"], part["lon"], part["lat"])])
        if n_alerts == 0:
            break
        fc = fc.filterBounds(alerts.geometry().bounds())       # only buffers that can touch an alert
        out = veg.reduceRegions(collection=fc, reducer=ee.Reducer.frequencyHistogram(),
                                scale=c["scale_m"], tileScale=c.get("tile_scale", 2)).getInfo()
        for f in out["features"]:
            for code, cnt in (f["properties"].get("histogram") or {}).items():
                rows.append({"static_id": f["properties"]["unique_id"], "year": year, "month": month,
                             "time_code": time_code, "defo_type": TYPES[int(float(code))],
                             "deforestation_m2": cnt * 900})
        print(f"  batch {k}: {min(i + n, len(locs)):,} of {len(locs):,} localities", flush=True)

    d = month_dir(cfg, year, month)
    long = pd.DataFrame(rows, columns=["static_id", "year", "month", "time_code", "defo_type", "deforestation_m2"])
    long.to_csv(d / "alerta_long.csv", index=False)
    wide = (long.pivot_table(index="static_id", columns="defo_type", values="deforestation_m2", aggfunc="sum")
                .reindex(columns=list(TYPES.values()), fill_value=0).add_suffix("_m2"))
    wide = (locs[["unique_id"]].merge(wide, left_on="unique_id", right_index=True, how="left").fillna(0)
                .assign(year=year, month=month))
    wide = wide[["unique_id", "year", "month", "primary_m2", "secondary_m2", "other_m2"]]
    wide.to_csv(d / "alerta.csv", index=False)
    print(f"Wrote {d / 'alerta.csv'}: {wide.primary_m2.sum() / 1e6:.2f} km² primary, "
          f"{wide.secondary_m2.sum() / 1e6:.2f} km² secondary, {wide.other_m2.sum() / 1e6:.2f} km² other; "
          f"{(wide.primary_m2 + wide.secondary_m2 > 0).sum():,} localities with deforestation")


if __name__ == "__main__":
    main()
