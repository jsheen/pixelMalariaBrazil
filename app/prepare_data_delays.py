"""Builds app/data/data_delays.js for the Delays tab: how long the satellite inputs take to become available.

    python3 app/prepare_data_delays.py

  Alerta deforestation   <out_dir>/alerta_vintages.csv (primary and secondary clearing within the 2 km buffers)
  Alerta illegal mining  <out_dir>/alerta_mining_polygons.gpkg (all illegal-mining alerts)
For each, the share of the cleared area known on the 10th of the month k months after the detection month (a clearing
is known from the first month whose 10th falls on or after its publication), pooled over detection years and by year.
The Alerta data includes publications up to ALERTA_TO, so a detection month only counts at k where the plan date is
before that. Also the release dates of the annual datasets. Summaries only: no locality data.
"""
import json
from datetime import datetime
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
ALERTA_TO = 2026 * 12 + 3 - 1          # publications up to 17 March 2026: plans to 10 March 2026 are complete
K = list(range(1, 25))
YEARS = range(2019, 2025)
# annual datasets: year of data -> public release (sources in docs/known_at_the_time.md)
ANNUAL = [
    {"data": "MapBiomas Collection 9 (land cover, mining)", "covers": "to 2023", "released": "21 Aug 2024",
     "lag": "about 7.5 months after the year ends", "source": "MapBiomas launch"},
    {"data": "MapBiomas Collection 10 (used here: forest area, forest edge)", "covers": "to 2024", "released": "13 Aug 2025",
     "lag": "about 7.5 months; revises past years", "source": "MapBiomas launch"},
    {"data": "MapBiomas Collection 11 (used here: garimpo map)", "covers": "to 2025", "released": "12 Aug 2026",
     "lag": "about 7.5 months; revises past years", "source": "MapBiomas launch"},
    {"data": "LandScan population", "covers": "2023", "released": "2 Dec 2024", "lag": "about 11 months",
     "source": "NGA / ORNL release"},
    {"data": "ERA5-Land climate (built from the daily aggregates)", "covers": "last month",
     "released": "daily data about 8 days behind (Earth Engine, checked 4 Dec 2026)",
     "lag": "known by the 10th; the ready-made monthly product lags over a month", "source": "ECMWF via Earth Engine"},
    {"data": "El Niño (ONI)", "covers": "last month", "released": "early the next month", "lag": "known by the 10th",
     "source": "NOAA CPC"},
]


def mi(s):
    """'YYYY-MM' or timestamps -> month index year*12 + month - 1."""
    d = pd.to_datetime(s)
    return (d.dt.year * 12 + d.dt.month - 1).to_numpy()


def curves(det, known, area):
    out = {"pooled": [], "years": {}}
    def share(mask):
        r = []
        for k in K:
            ok = mask & (det + k <= ALERTA_TO)
            a = area[ok].sum()
            r.append(None if a == 0 or ok.sum() < 20 else round(float(area[ok & (known <= det + k)].sum() / a), 3))
        return r
    out["pooled"] = share((det >= 2020 * 12) & (det + max(K) <= ALERTA_TO))   # followed for all 24 months
    for y in YEARS:
        out["years"][str(y)] = share((det >= y * 12) & (det < (y + 1) * 12))
    out["area_ha"] = {str(y): round(float(area[(det >= y * 12) & (det < (y + 1) * 12)].sum() / 1e4)) for y in YEARS}
    return out


def main():
    cfg = yaml.safe_load((ROOT / "pipeline/config.yml").read_text())
    out_dir = Path(cfg["out_dir"]).expanduser()
    v = pd.read_csv(out_dir / "alerta_vintages.csv")
    v = v[v.defo_type.isin(["primary", "secondary"])]
    defo = curves(mi(v.det_month), mi(v.known_from), v.deforestation_m2.to_numpy())

    g = gpd.read_file(out_dir / "alerta_mining_polygons.gpkg", ignore_geometry=True)
    g = g[g.VPRESSAO == "ilegal_mining"]
    pub = pd.to_datetime(g.pub) - pd.Timedelta(days=10)               # known from the first 10th on or after publication
    known = (pub.dt.year * 12 + pub.dt.month - 1).to_numpy() + 1
    mine = curves(mi(g.det), known, g.AREAHA.to_numpy() * 1e4)

    res = {"created": datetime.now().strftime("%Y-%m-%d %H:%M"), "k": K, "alerta_to": "17 Mar 2026",
           "deforestation": defo, "mining": mine, "annual": ANNUAL}
    fo = ROOT / "app/data/data_delays.js"
    fo.write_text("window.DATA_DELAYS = " + json.dumps(res, separators=(",", ":")) + ";\n")
    for n, c in [("deforestation", defo), ("illegal mining", mine)]:
        print(f"{n}: known after 1/3/6/12 months (detections Jan 2020 - Mar 2024): " +
              " / ".join(f"{100 * c['pooled'][k - 1]:.0f}%" for k in (1, 3, 6, 12)))
    print(f"Wrote {fo}")


if __name__ == "__main__":
    main()
