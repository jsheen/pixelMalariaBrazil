"""Mining layers for the weekly page's map (private page only): app/data/mining_weekly.js (window.MINING_WEEKLY).

    python app/weekly/prepare_mining_weekly.py [--year 2024]

Weekly copy of app/prepare_mining_data.py, by epi week instead of calendar month:
  i, t, y, w, ill, n, ha, pub   MapBiomas Alerta mining alerts touching a locality's 2 km buffer, one row per locality,
                                detection epi week and legal status (ill = 1 illegal), for --year and the year before
                                (t = global week index, for the 52-week window). The page circles this week's, and
                                rings localities with an illegal clearing in the 52 weeks before (t-52 .. t-1, as the
                                weekly model's Alerta input).
  g                             garimpo (exposed or revegetated) in the 2 km buffer on the MapBiomas map of the year
                                before (the weekly model's map input): {map_year, i, ha}.
i indexes the weekly page's localities (app/data/weekly.js). Inputs as app/prepare_mining_data.py. Output has true
positions: local only (app/weekly/build_public_weekly.py doesn't copy it).
"""
import argparse
import json
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "pipeline/weekly"))
from common import load_config, localities  # noqa: E402
from epiweek import epiweek, week_index  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--year", type=int, default=2024)
yr = ap.parse_args().year
cfg = load_config(); out_dir = Path(cfg["out_dir"])

# weekly page's localities: codes -> unique_id -> weekly index
s = (ROOT / "app/data/weekly.js").read_text()
wk_codes = json.loads(s[s.index("{"): s.rindex("}") + 1])["locs"]["id"]
codes = pd.read_csv(Path("~/pixelMalariaBrazil_secrets/app_locality_codes.csv").expanduser(), dtype={"unique_id": str})
uid = dict(zip(codes.code, codes.unique_id))
idx = {uid[c]: k for k, c in enumerate(wk_codes)}

# --- Alerta alerts touching the 2 km buffer, detected in epi years yr-1 or yr -------------------------------------
loc = localities(cfg); loc = loc[loc.unique_id.isin(idx)]
buf = gpd.GeoDataFrame(loc[["unique_id"]], geometry=gpd.points_from_xy(loc.lon, loc.lat), crs=4326).to_crs(5880)
buf["geometry"] = buf.buffer(2000)
a = gpd.read_file(out_dir / "alerta_mining_polygons.gpkg")
ew = [epiweek(d.date()) for d in a.det]
a["y"], a["w"] = [e[0] for e in ew], [e[1] for e in ew]
a = a[a.y.isin([yr - 1, yr])].reset_index(drop=True)
a["aid"] = a.index
j = gpd.sjoin(buf, a.to_crs(5880), predicate="intersects")
j["ill"] = (j.VPRESSAO == "ilegal_mining").astype(int)
r = (j.groupby(["unique_id", "y", "w", "ill"])
      .agg(n=("aid", "nunique"), ha=("AREAHA", "sum"), pub=("pub", "min")).reset_index())
r["i"] = r.unique_id.map(idx)
r["t"] = [week_index(y, w) for y, w in zip(r.y, r.w)]
r = r.sort_values(["t", "i"])

# --- garimpo on the map of the year before ------------------------------------------------------------------------
g = pd.read_csv(out_dir / f"mining_{yr - 1}.csv", dtype={"unique_id": str})
g = g[(g.garimpo_m2 > 0) & g.unique_id.isin(idx)]
g = g.assign(i=g.unique_id.map(idx), ha=(g.garimpo_m2 / 1e4).round(1)).sort_values("i")

out = {"year": yr, "t0": week_index(yr, 1), "i": r.i.tolist(), "t": r.t.tolist(), "y": r.y.tolist(), "w": r.w.tolist(),
       "ill": r.ill.tolist(), "n": r.n.tolist(), "ha": r.ha.round(1).tolist(), "pub": r.pub.dt.strftime("%Y-%m-%d").tolist(),
       "g": {"map_year": yr - 1, "i": g.i.tolist(), "ha": g.ha.tolist()}}
f = ROOT / "app/data/mining_weekly.js"
f.write_text("window.MINING_WEEKLY = " + json.dumps(out, separators=(",", ":")) + ";\n")
print(f"Wrote {f}: {len(r)} alert rows ({(r.y == yr).sum()} in epi year {yr}), {len(g)} localities with garimpo "
      f"on the {yr - 1} map")
