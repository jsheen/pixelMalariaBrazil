"""Mining layers for the map (private page only): app/data/mining.js (window.MINING).

    python app/prepare_mining_data.py --year 2024

  i, m, ill, n, ha, pub   MapBiomas Alerta mining alerts touching a locality's 2 km buffer, one row per locality,
                          detection month and legal status (ill = 1 illegal), for --year and the year before:
                          y = detection year. The page circles this month's, and rings localities with an illegal
                          clearing in the 12 months before (t-12 .. t-1, as the model's Alerta input).
  g                       garimpo (exposed or revegetated; not industrial) in the 2 km buffer on the MapBiomas
                          Collection 11 map of the year before (pipeline/pull_mining.py; as the model's map input,
                          known from January):
                          {map_year, i, ha}.
Inputs: <out_dir>/alerta_mining_polygons.gpkg, <out_dir>/mining_<year-1>.csv,
~/pixelMalariaBrazil_secrets/app_locality_codes.csv (page index -> unique_id). Output has true positions: local only.
"""
import argparse
import json
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
from common import load_config, localities  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--year", type=int, required=True)
yr = ap.parse_args().year
cfg = load_config(); out_dir = Path(cfg["out_dir"])

codes = pd.read_csv(Path("~/pixelMalariaBrazil_secrets/app_locality_codes.csv").expanduser(), dtype={"unique_id": str})
idx = dict(zip(codes.unique_id, codes["index"]))

# --- Alerta alerts touching the 2 km buffer, detected in yr-1 or yr ---------------------------------------------
loc = localities(cfg); loc = loc[loc.unique_id.isin(idx)]
buf = gpd.GeoDataFrame(loc[["unique_id"]], geometry=gpd.points_from_xy(loc.lon, loc.lat), crs=4326).to_crs(5880)
buf["geometry"] = buf.buffer(2000)
a = gpd.read_file(out_dir / "alerta_mining_polygons.gpkg")
a = a[a.det.dt.year.isin([yr - 1, yr])].reset_index(drop=True)
a["aid"] = a.index
j = gpd.sjoin(buf, a.to_crs(5880), predicate="intersects")
j["y"], j["m"], j["ill"] = j.det.dt.year, j.det.dt.month, (j.VPRESSAO == "ilegal_mining").astype(int)
r = (j.groupby(["unique_id", "y", "m", "ill"])
      .agg(n=("aid", "nunique"), ha=("AREAHA", "sum"), pub=("pub", "min")).reset_index())
r["i"] = r.unique_id.map(idx)
r = r.sort_values(["y", "m", "i"])

# --- garimpo on the map of the year before ------------------------------------------------------------------------
g = pd.read_csv(out_dir / f"mining_{yr - 1}.csv", dtype={"unique_id": str})
g = g[(g.garimpo_m2 > 0) & g.unique_id.isin(idx)]
g = g.assign(i=g.unique_id.map(idx), ha=(g.garimpo_m2 / 1e4).round(1)).sort_values("i")

out = {"year": yr, "i": r.i.tolist(), "y": r.y.tolist(), "m": r.m.tolist(), "ill": r.ill.tolist(),
       "n": r.n.tolist(), "ha": r.ha.round(1).tolist(), "pub": r.pub.dt.strftime("%Y-%m-%d").tolist(),
       "g": {"map_year": yr - 1, "i": g.i.tolist(), "ha": g.ha.tolist()}}
f = ROOT / "app/data/mining.js"
f.write_text("window.MINING = " + json.dumps(out, separators=(",", ":")) + ";\n")
print(f"Wrote {f}: {len(r)} alert rows ({(r.y == yr).sum()} in {yr}), {len(g)} localities with garimpo "
      f"on the {yr - 1} map")
