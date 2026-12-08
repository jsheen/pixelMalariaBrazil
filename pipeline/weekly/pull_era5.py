"""Weekly temperature (max, °C) and rainfall (total, mm) per 2 km locality buffer from ERA5-Land, by epi week.

    python pipeline/weekly/pull_era5.py --week 2025-W07   ->  <out_dir>/2025-W07/era5.csv          (real time)
    python pipeline/weekly/pull_era5.py --year 2019       ->  <history_pulls>/era5_2019.csv         (history: every
                                                              epi week of epi year 2019, for src/data/weekly/1_merge.R)

The monthly method (pipeline/pull_era5.py) applied to the 7 days of each epi week (Sunday to Saturday):
  - ECMWF/ERA5_LAND/DAILY_AGGR
  - temp_c_weekly_max      = max over the week of temperature_2m_max, K -> °C
  - precip_mm_weekly_total = sum over the week of total_precipitation_sum, each day clamped at 0, m -> mm
  - mean over each buffer (buffer error 100 m) on the native ERA5-Land grid, cells weighted by overlap
The daily aggregates reach Earth Engine about 5 days late: the script stops if days of the week are missing.
"""
import argparse
import datetime as dt

import pandas as pd

from epiweek import (buffers, ee_init, history_dir, load_config, localities, parse_week, week_dir, week_start,
                     weeks_in_year)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--week", help="YYYY-Www")
    g.add_argument("--year", type=int, help="epi year (history)")
    args = ap.parse_args()
    cfg = load_config()
    ee = ee_init(cfg)

    if args.week:
        y, w = parse_week(args.week); weeks = [(y, w)]
    else:
        y = args.year; weeks = [(y, w) for w in range(1, weeks_in_year(y) + 1)]

    daily = ee.ImageCollection(cfg["era5"]["collection"]).select(["temperature_2m_max", "total_precipitation_sum"])
    proj = ee.Image(daily.first()).projection()
    bands = []
    for yy, ww in weeks:
        s = week_start(yy, ww)
        start = ee.Date(s.isoformat())
        wcol = daily.filterDate(start, start.advance(7, "day"))
        if args.week:
            n_days = wcol.size().getInfo()
            if n_days < 7:
                raise SystemExit(f"ERA5-Land daily has {n_days} of 7 days for {args.week} so far: try again later.")
        tmax = wcol.select("temperature_2m_max").max().subtract(273.15).rename(f"t_{ww:02d}")
        ptot = (wcol.select("total_precipitation_sum").map(lambda im: im.max(0)).sum()
                    .multiply(1000).rename(f"p_{ww:02d}"))
        bands += [tmax, ptot]
    if not args.week:
        last = week_start(*weeks[-1]) + dt.timedelta(days=6)
        have = daily.filterDate(week_start(y, 1).isoformat(), (last + dt.timedelta(days=1)).isoformat()).size().getInfo()
        need = (last - week_start(y, 1)).days + 1
        if have < need:
            print(f"Note: ERA5-Land has {have} of {need} days of epi year {y}: weeks not yet complete come out short.")
    img = ee.Image.cat(bands).setDefaultProjection(proj)

    locs = localities(cfg)
    n = cfg["earth_engine"]["batch_size"]
    if not args.week:
        n = max(100, n // 4)                        # ~106 bands per feature: smaller requests
    rows = []
    for k, i in enumerate(range(0, len(locs), n), start=1):
        out = img.reduceRegions(collection=buffers(ee, cfg, locs.iloc[i:i + n], 100), reducer=ee.Reducer.mean(),
                                crs=proj, tileScale=1).getInfo()
        rows += [f["properties"] for f in out["features"]]
        print(f"  batch {k}: {len(rows):,} of {len(locs):,} localities", flush=True)

    wide = pd.DataFrame(rows)
    long = pd.concat([pd.DataFrame({"unique_id": wide["unique_id"], "year": yy, "week": ww,
                                    "temp_c_weekly_max": wide.get(f"t_{ww:02d}"),
                                    "precip_mm_weekly_total": wide.get(f"p_{ww:02d}")}) for yy, ww in weeks],
                     ignore_index=True)
    out = week_dir(cfg, *weeks[0]) / "era5.csv" if args.week else history_dir(cfg) / f"era5_{y}.csv"
    long.to_csv(out, index=False)
    print(f"Wrote {out} ({len(long):,} locality-weeks, {long.isna().any(axis=1).sum()} with missing values)")


if __name__ == "__main__":
    main()
