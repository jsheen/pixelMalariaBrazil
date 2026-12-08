"""Fetch one epi week of validated MapBiomas Alerta alerts (polygons) from the official API (weekly copy of
pipeline/fetch_alerta.py).

    MAPBIOMAS_ALERTA_EMAIL=... MAPBIOMAS_ALERTA_PASSWORD=... python pipeline/weekly/fetch_alerta.py --week 2025-W07
        ->  <out_dir>/2025-W07/alerta_polygons.geojson   (alerts within reach of a locality buffer)

API: GraphQL v2 at https://plataforma.alerta.mapbiomas.org/api/v2/graphql (docs:
https://plataforma.alerta.mapbiomas.org/api/docs/index.html). Login is your own MapBiomas Alerta account
(email verified; there are no service accounts), given in the two environment variables above: never in
config.yml or the repo. Alerts are filtered by detection date (dateType DetectedAt) to the week (Sunday to
Saturday) and paged through `page`/`limit`. Alerts are published weekly after validation, so recent weeks keep
growing: re-fetch them later.

pipeline/weekly/pull_alerta.py then uses these polygons (alerta.source: api) instead of the uploaded mb_alerta asset.
"""
import argparse
import json
import os
import time

import requests

import datetime as dt

from epiweek import load_config, localities, parse_week, week_dir, week_start

URL = "https://plataforma.alerta.mapbiomas.org/api/v2/graphql"

SIGN_IN = """mutation signIn($email: String!, $password: String!) { signIn(email: $email, password: $password) { token } }"""
ALERTS = """query alerts($page: Int, $limit: Int, $startDate: BaseDate, $endDate: BaseDate, $dateType: DateTypes) {
  alerts(page: $page, limit: $limit, startDate: $startDate, endDate: $endDate, dateType: $dateType) {
    collection { alertCode detectedAt publishedAt areaHa geometryWkt }
    metadata { currentPage totalPages totalCount }
  }
}"""


def gql(query, variables, token=None):
    h = {"Content-Type": "application/json"}
    if token:
        h["Authorization"] = f"Bearer {token}"
    for attempt in range(4):
        r = requests.post(URL, json={"query": query, "variables": variables}, headers=h, timeout=120)
        if r.status_code == 200:
            out = r.json()
            if out.get("errors"):
                raise SystemExit(f"API error: {out['errors'][0].get('message')}")
            return out["data"]
        time.sleep(5 * (attempt + 1))
    raise SystemExit(f"API request failed with HTTP {r.status_code}: {r.text[:200]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--week", required=True, help="YYYY-Www")
    ap.add_argument("--limit", type=int, default=100, help="alerts per page")
    args = ap.parse_args()
    cfg = load_config()
    year, week = parse_week(args.week)
    email, pw = os.environ.get("MAPBIOMAS_ALERTA_EMAIL"), os.environ.get("MAPBIOMAS_ALERTA_PASSWORD")
    if not email or not pw:
        raise SystemExit("Set MAPBIOMAS_ALERTA_EMAIL and MAPBIOMAS_ALERTA_PASSWORD (your MapBiomas Alerta login).")

    from shapely import wkt
    from shapely.geometry import mapping
    import geopandas as gpd

    token = gql(SIGN_IN, {"email": email, "password": pw})["signIn"]["token"]
    s = week_start(year, week)
    start, end = s.isoformat(), (s + dt.timedelta(days=6)).isoformat()
    rows, page = [], 1
    while True:
        d = gql(ALERTS, {"page": page, "limit": args.limit, "startDate": start, "endDate": end,
                         "dateType": "DetectedAt"}, token)["alerts"]
        rows += d["collection"]
        meta = d["metadata"]
        print(f"  page {meta['currentPage']} of {meta['totalPages']} ({len(rows):,} of {meta['totalCount']:,} alerts)", flush=True)
        if page >= (meta["totalPages"] or 0):
            break
        page += 1
    rows = [a for a in rows if start <= str(a["detectedAt"])[:10] <= end and a.get("geometryWkt")]

    # keep only alerts that can touch a locality buffer (alerts cover all of Brazil)
    locs = localities(cfg)
    buf = gpd.GeoDataFrame(geometry=gpd.points_from_xy(locs.lon, locs.lat), crs=4326).to_crs(5880).buffer(cfg["buffer_km"] * 1000)
    al = gpd.GeoDataFrame([{k: a[k] for k in ("alertCode", "detectedAt", "publishedAt", "areaHa")} for a in rows],
                          geometry=[wkt.loads(a["geometryWkt"]) for a in rows], crs=4326)
    near = al.to_crs(5880).intersects(buf.union_all()) if len(al) else []
    al = al[near] if len(al) else al
    # detection date as ms since epoch, the DATADETEC convention of the uploaded asset
    al["DATADETEC"] = (gpd.pd.to_datetime(al["detectedAt"]).astype("int64") // 10**6) if len(al) else []
    out = week_dir(cfg, year, week) / "alerta_polygons.geojson"
    with open(out, "w") as f:
        json.dump({"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {"alertCode": str(r.alertCode), "DATADETEC": int(r.DATADETEC),
                                               "areaHa": r.areaHa}, "geometry": mapping(r.geometry)}
            for r in al.itertuples()]}, f)
    print(f"Wrote {out}: {len(al):,} of {len(rows):,} alerts within {cfg['buffer_km']} km of a locality "
          f"({al.areaHa.sum() if len(al) else 0:,.0f} ha)")


if __name__ == "__main__":
    main()
