"""Monthly temperature (max, °C) and rainfall (total, mm) per 2 km locality buffer from ERA5-Land.

    python pipeline/pull_era5.py --month 2025-01      ->  <out_dir>/2025-01/era5.csv

Same method as the Earth Engine export the model's climate came from (Climate_ERA5_Monthly_*_<year>.csv;
2 km buffers despite the "7km" in the name):
  - ECMWF/ERA5_LAND/DAILY_AGGR, the days of the month
  - temp_c_monthly_max      = max over the month of temperature_2m_max (= hottest hour), K -> °C
  - precip_mm_monthly_total = sum over the month of total_precipitation_sum, each day clamped at 0, m -> mm
  - mean over each buffer (buffer error 100 m) on the native ERA5-Land grid, cells weighted by overlap
The daily aggregates appear in Earth Engine some days after the month ends: the script stops if days are missing.
"""
import argparse
import calendar

from common import ee_init, load_config, localities, month_dir, parse_month


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--month", required=True, help="YYYY-MM")
    args = ap.parse_args()
    cfg = load_config(); c = cfg["era5"]
    year, month = parse_month(args.month)
    ee = ee_init(cfg)

    daily = ee.ImageCollection(c["collection"]).select(["temperature_2m_max", "total_precipitation_sum"])
    proj = ee.Image(daily.first()).projection()
    start = ee.Date.fromYMD(year, month, 1)
    mcol = daily.filterDate(start, start.advance(1, "month"))
    n_days, need = mcol.size().getInfo(), calendar.monthrange(year, month)[1]
    if n_days < need:
        raise SystemExit(f"ERA5-Land daily has {n_days} of {need} days for {args.month} so far: try again later.")
    tmax = mcol.select("temperature_2m_max").max().subtract(273.15).rename("temp_c_monthly_max")
    ptot = (mcol.select("total_precipitation_sum").map(lambda im: im.max(0)).sum()
                .multiply(1000).rename("precip_mm_monthly_total"))
    img = tmax.addBands(ptot).setDefaultProjection(proj)

    locs = localities(cfg)
    n, r = cfg["earth_engine"]["batch_size"], cfg["buffer_km"] * 1000
    rows = []
    for k, i in enumerate(range(0, len(locs), n), start=1):
        part = locs.iloc[i:i + n]
        fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(x), float(y)]).buffer(r, 100), {"unique_id": u})
                                   for u, x, y in zip(part["unique_id"], part["lon"], part["lat"])])
        out = img.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), crs=proj, tileScale=1).getInfo()
        rows += [f["properties"] for f in out["features"]]
        print(f"  batch {k}: {len(rows):,} of {len(locs):,} localities", flush=True)

    import pandas as pd
    df = pd.DataFrame(rows).assign(year=year, month=month)
    df = df[["unique_id", "year", "month", "temp_c_monthly_max", "precip_mm_monthly_total"]]
    out = month_dir(cfg, year, month) / "era5.csv"
    df.to_csv(out, index=False)
    print(f"Wrote {out} ({len(df):,} localities, {df.isna().any(axis=1).sum()} with missing values)")


if __name__ == "__main__":
    main()
