"""MapBiomas Alerta mining clearings per 2 km locality buffer, by detection WEEK and the week they became known
(weekly copy of pipeline/pull_alerta_mining.py).

    python pipeline/weekly/pull_alerta_mining.py [--from 2019-W01] [--to 2024-W52]
        ->  <history_pulls>/alerta_mining_vintages_weekly.csv
            (unique_id, det_week, known_from, mining_type, mining_m2; weeks as YYYY-Www)

Cause of clearing (VPRESSAO): "ilegal_mining" -> illegal, "mining" -> legal. `known_from` as in
weekly/pull_alerta_vintages.py: the first plan week whose plan day (Sunday + weekly.plan_offset_days) falls on or
after publication (DTPUBLI). Rasterised at 30 m, earliest detection wins on overlap. Before 2019 weekly mining
clearings are unknown, not zero.
"""
import argparse

import pandas as pd

from epiweek import buffers, ee_init, history_dir, load_config, localities, parse_week, week_from_index, week_index, \
    week_label, week_start

CAUSES = {"ilegal_mining": 1, "mining": 2}
TYPES = {1: "illegal", 2: "legal"}
BASE_WEEK = week_index(2019, 1)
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
    t0 = ee.Date(week_start(*w0).isoformat()); t1 = ee.Date(week_start(*w1).isoformat()).advance(7, "day")

    cause = ee.Dictionary(CAUSES)
    alerts = (ee.FeatureCollection(c["asset"])
              .filter(ee.Filter.inList("VPRESSAO", list(CAUSES)))
              .filter(ee.Filter.gte(c["date_property"], t0.millis()))
              .filter(ee.Filter.lt(c["date_property"], t1.millis())))

    def code(f):                                    # (detection week * 1000 + known week) * 10 + type
        det = ee.Number(f.get(c["date_property"])).subtract(base).divide(WEEK_MS).floor()
        known = ee.Number(f.get("DTPUBLI")).subtract(base).subtract(off_ms).divide(WEEK_MS).ceil().max(det)
        return f.set("code", det.multiply(1000).add(known).multiply(10).add(cause.getNumber(f.get("VPRESSAO"))))
    img = alerts.map(code).reduceToImage(["code"], ee.Reducer.min()).int().rename("code")

    locs = localities(cfg).sort_values("lon").reset_index(drop=True)
    n = cfg["earth_engine"]["batch_size"]
    rows = []
    for k, i in enumerate(range(0, len(locs), n), start=1):
        out = img.reduceRegions(collection=buffers(ee, cfg, locs.iloc[i:i + n]), reducer=ee.Reducer.frequencyHistogram(),
                                scale=c["scale_m"], tileScale=c.get("tile_scale", 2)).getInfo()
        for f in out["features"]:
            for key, cnt in (f["properties"].get("histogram") or {}).items():
                v = int(float(key)); typ = v % 10; det = (v // 10) // 1000; known = (v // 10) % 1000
                rows.append((f["properties"]["unique_id"], det, known, TYPES[typ], cnt * 900))
        print(f"  batch {k}: {min(i + n, len(locs)):,} of {len(locs):,} localities ({len(rows):,} rows)", flush=True)

    lab = lambda k: week_label(*week_from_index(BASE_WEEK + k))
    df = pd.DataFrame(rows, columns=["unique_id", "det", "known", "mining_type", "mining_m2"])
    lag = df.known - df.det
    df["det_week"] = df.det.map(lab); df["known_from"] = df.known.map(lab)
    df = df.groupby(["unique_id", "det_week", "known_from", "mining_type"], as_index=False).mining_m2.sum()
    out = history_dir(cfg) / "alerta_mining_vintages_weekly.csv"
    df.to_csv(out, index=False)
    print(f"Wrote {out}: {len(df):,} rows, {df.unique_id.nunique():,} localities with a mining clearing in the buffer")
    print(f"  weeks from detection to being known: median {lag.median():.0f}, 90th pct {lag.quantile(.9):.0f}")


if __name__ == "__main__":
    main()
