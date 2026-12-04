"""MapBiomas Alerta mining clearings per 2 km locality buffer, by detection month and by when they became known.

    python pipeline/pull_alerta_mining.py [--from 2019-01] [--to 2024-12]
        ->  <out_dir>/alerta_mining_vintages.csv  (unique_id, det_month, known_from, mining_type, mining_m2)

The companion of pull_alerta_vintages.py (deforestation by forest type), for the alerts whose cause of clearing
(VPRESSAO, the pressure vector) is mining: "ilegal_mining" -> illegal, "mining" -> legal (Alerta records legal status, not whether it is garimpo or
industrial). `known_from` is the first planning month whose 10th falls on or after the alert's publication date
(DTPUBLI), so a clearing detected in month d counts at planning month P only if known_from <= P. Alerts are
rasterised at 30 m and the earliest detection wins where they overlap, as in pull_alerta_vintages.py. Alerta starts
in 2019: before that, monthly mining clearings are unknown, not zero.
"""
import argparse
from pathlib import Path

import pandas as pd

from common import ee_init, load_config, localities

CAUSES = {"ilegal_mining": 1, "mining": 2}          # VPRESSAO value -> code
TYPES = {1: "illegal", 2: "legal"}
BASE_YEAR = 2019                                    # month index 0 = January 2019


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="start", default="2019-01")
    ap.add_argument("--to", dest="end", default="2024-12")
    args = ap.parse_args()
    cfg = load_config(); c = cfg["alerta"]
    ee = ee_init(cfg)
    y0, m0 = map(int, args.start.split("-")); y1, m1 = map(int, args.end.split("-"))

    def midx(d):                                    # ee.Date -> months since January BASE_YEAR
        return d.get("year").subtract(BASE_YEAR).multiply(12).add(d.get("month")).subtract(1)

    cause = ee.Dictionary(CAUSES)
    alerts = (ee.FeatureCollection(c["asset"])
              .filter(ee.Filter.inList("VPRESSAO", list(CAUSES)))
              .filter(ee.Filter.gte(c["date_property"], ee.Date.fromYMD(y0, m0, 1).millis()))
              .filter(ee.Filter.lt(c["date_property"], ee.Date.fromYMD(y1, m1, 1).advance(1, "month").millis())))

    def code(f):                                    # (detection month * 1000 + known month) * 10 + type
        det = midx(ee.Date(f.get(c["date_property"])))
        known = midx(ee.Date(f.get("DTPUBLI")).advance(-10, "day")).add(1)   # first 10th on/after publication
        return f.set("code", det.multiply(1000).add(known).multiply(10).add(cause.getNumber(f.get("VPRESSAO"))))
    img = alerts.map(code).reduceToImage(["code"], ee.Reducer.min()).int().rename("code")   # earliest detection wins

    locs = localities(cfg).sort_values("lon").reset_index(drop=True)
    n, r = cfg["earth_engine"]["batch_size"], cfg["buffer_km"] * 1000
    rows = []
    for k, i in enumerate(range(0, len(locs), n), start=1):
        part = locs.iloc[i:i + n]
        fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(x), float(y)]).buffer(r), {"unique_id": u})
                                   for u, x, y in zip(part["unique_id"], part["lon"], part["lat"])])
        out = img.reduceRegions(collection=fc, reducer=ee.Reducer.frequencyHistogram(),
                                scale=c["scale_m"], tileScale=c.get("tile_scale", 2)).getInfo()
        for f in out["features"]:
            for key, cnt in (f["properties"].get("histogram") or {}).items():
                v = int(float(key)); typ = v % 10; det = (v // 10) // 1000; known = (v // 10) % 1000
                rows.append((f["properties"]["unique_id"], det, known, TYPES[typ], cnt * 900))
        print(f"  batch {k}: {min(i + n, len(locs)):,} of {len(locs):,} localities ({len(rows):,} rows)", flush=True)

    lab = lambda k: f"{BASE_YEAR + k // 12:04d}-{k % 12 + 1:02d}"
    df = pd.DataFrame(rows, columns=["unique_id", "det", "known", "mining_type", "mining_m2"])
    df["det_month"] = df.det.map(lab); df["known_from"] = df.known.map(lab)
    df = (df.groupby(["unique_id", "det_month", "known_from", "mining_type"], as_index=False).mining_m2.sum())
    out = Path(cfg["out_dir"]) / "alerta_mining_vintages.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    yr = df.det_month.str[:4]
    print(f"Wrote {out}: {len(df):,} rows, {df.unique_id.nunique():,} localities with a mining clearing in the buffer")
    print("  locality-months by detection year: " + ", ".join(f"{y}: {n}" for y, n in yr.value_counts().sort_index().items()))
    lag = (pd.to_datetime(df.known_from) - pd.to_datetime(df.det_month)).dt.days / 30.44
    print(f"  months from detection to being known: median {lag.median():.1f}, 90th pct {lag.quantile(.9):.1f}")


if __name__ == "__main__":
    main()
