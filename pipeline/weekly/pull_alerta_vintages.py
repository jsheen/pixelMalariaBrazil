"""MapBiomas Alerta per 2 km locality buffer by detection WEEK and by the week it became known (weekly copy of
pipeline/pull_alerta_vintages.py). Also the weekly Alerta history read by src/data/weekly/0_allocate.R.

    python pipeline/weekly/pull_alerta_vintages.py [--from 2019-W01] [--to 2024-W52]
        ->  <history_pulls>/alerta_vintages_weekly.csv
            (unique_id, det_week, known_from, defo_type, deforestation_m2; weeks as YYYY-Www)

`known_from` is the first plan week whose plan day (its Sunday + weekly.plan_offset_days) falls on or after the
alert's publication date (DTPUBLI), so deforestation detected in week d counts at plan week P only if
known_from <= P. Summed over known_from it is the weekly Alerta by detection week. Same pixel method as the
monthly export: alerts rasterised at 30 m, earliest detection wins on overlap, pixels typed by the MapBiomas
deforestation / secondary-vegetation map of the year before detection (2 -> primary, 3 or 5 -> secondary,
else other). Uses the uploaded asset (alerta.asset), with DATADETEC and DTPUBLI in ms since epoch.
"""
import argparse

import pandas as pd

from epiweek import buffers, ee_init, history_dir, load_config, localities, parse_week, week_from_index, week_index, \
    week_label, week_start

TYPES = {1: "primary", 2: "secondary", 3: "other"}
BASE_WEEK = week_index(2019, 1)               # local index 0 = 2019-W01 (Sunday 30 Dec 2018); Alerta starts in 2019
WEEK_MS = 7 * 86400000


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="start", default="2019-W01")
    ap.add_argument("--to", dest="end", default="2024-W52")
    args = ap.parse_args()
    cfg = load_config(); c = cfg["alerta"]
    ee = ee_init(cfg)
    w0, w1 = parse_week(args.start), parse_week(args.end)
    base = ee.Date(week_start(2019, 1).isoformat()).millis()
    off_ms = cfg["weekly"]["plan_offset_days"] * 86400000

    def widx(ms):                                 # ms since epoch -> weeks since 2019-W01
        return ee.Number(ms).subtract(base).divide(WEEK_MS).floor()

    t0 = ee.Date(week_start(*w0).isoformat()); t1 = ee.Date(week_start(*w1).isoformat()).advance(7, "day")
    alerts = (ee.FeatureCollection(c["asset"])
              .filter(ee.Filter.gte(c["date_property"], t0.millis()))
              .filter(ee.Filter.lt(c["date_property"], t1.millis())))

    def code(f):
        det = widx(f.get(c["date_property"]))
        # first week whose plan day (Sunday + offset) is on/after publication
        known = ee.Number(f.get("DTPUBLI")).subtract(base).subtract(off_ms).divide(WEEK_MS).ceil()
        return f.set("code", det.multiply(1000).add(known.max(det)))
    code_img = alerts.map(code).reduceToImage(["code"], ee.Reducer.min()).int()     # earliest detection wins

    # MapBiomas year of the detection week: the year of its Sunday (approximate at the turn of the year)
    det_year = ee.Image(0)
    for yr in range(w0[0], w1[0] + 1):
        lo, hi = week_index(yr, 1) - BASE_WEEK, week_index(yr + 1, 1) - BASE_WEEK
        det_week = code_img.divide(1000).floor()
        det_year = det_year.where(det_week.gte(lo).And(det_week.lt(hi)), yr)
    sv = ee.Image(c["secondary_asset"]).unmask(0)
    prior = ee.Image(0)
    for yr in range(w0[0], w1[0] + 1):
        prior = prior.where(det_year.eq(yr), sv.select(f"classification_{min(yr - 1, c['last_sv_year'])}"))
    veg = ee.Image(3).where(prior.eq(2), 1).where(prior.eq(3).Or(prior.eq(5)), 2)
    full = code_img.multiply(10).add(veg).int().rename("code")

    locs = localities(cfg).sort_values("lon").reset_index(drop=True)
    n = cfg["earth_engine"]["batch_size"]
    rows = []
    for k, i in enumerate(range(0, len(locs), n), start=1):
        out = full.reduceRegions(collection=buffers(ee, cfg, locs.iloc[i:i + n]), reducer=ee.Reducer.frequencyHistogram(),
                                 scale=c["scale_m"], tileScale=c.get("tile_scale", 2)).getInfo()
        for f in out["features"]:
            for key, cnt in (f["properties"].get("histogram") or {}).items():
                v = int(float(key)); typ = v % 10; det = (v // 10) // 1000; known = (v // 10) % 1000
                rows.append((f["properties"]["unique_id"], det, known, TYPES[typ], cnt * 900))
        print(f"  batch {k}: {min(i + n, len(locs)):,} of {len(locs):,} localities ({len(rows):,} rows)", flush=True)

    lab = lambda k: week_label(*week_from_index(BASE_WEEK + k))
    df = pd.DataFrame(rows, columns=["unique_id", "det", "known", "defo_type", "deforestation_m2"])
    lag = df.known - df.det
    df["det_week"] = df.det.map(lab); df["known_from"] = df.known.map(lab)
    df = df.groupby(["unique_id", "det_week", "known_from", "defo_type"], as_index=False).deforestation_m2.sum()
    out = history_dir(cfg) / "alerta_vintages_weekly.csv"
    df.to_csv(out, index=False)
    print(f"Wrote {out}: {len(df):,} rows; weeks from detection to being known: "
          f"median {lag.median():.0f}, 90th pct {lag.quantile(.9):.0f} (area-unweighted)")


if __name__ == "__main__":
    main()
