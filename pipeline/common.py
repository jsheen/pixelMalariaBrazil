"""Shared helpers for the pull scripts: config, month folders, locality buffers, Earth Engine batching."""
import os
import re
from pathlib import Path

import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent


def load_config(path=None):
    with open(path or os.environ.get("PIPELINE_CONFIG") or HERE / "config.yml") as f:
        cfg = yaml.safe_load(f)

    def expand(x):
        if isinstance(x, dict):
            return {k: expand(v) for k, v in x.items()}
        if isinstance(x, list):
            return [expand(v) for v in x]
        return os.path.expanduser(x) if isinstance(x, str) and x.startswith("~") else x

    return expand(cfg)


def require(value, name):
    """Stop with a clear message when a FILL IN setting has not been set."""
    if value is None or (isinstance(value, str) and value.strip().upper().startswith("FILL IN")):
        raise SystemExit(f"Set {name} in pipeline/config.yml first.")
    return value


def parse_month(s):
    m = re.fullmatch(r"(\d{4})-(\d{2})", s)
    if not m or not 1 <= int(m.group(2)) <= 12:
        raise SystemExit(f"Month must look like 2025-01, got {s!r}")
    return int(m.group(1)), int(m.group(2))


def month_dir(cfg, year, month):
    d = Path(cfg["out_dir"]) / f"{year:04d}-{month:02d}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def localities(cfg):
    """Locality points (unique_id, lon, lat), minus the ones dropped for coordinate errors."""
    import geopandas as gpd

    g = gpd.read_file(cfg["localities"]).to_crs(4326)
    g["unique_id"] = g["unique_id"].astype(str)
    drop = cfg.get("dropped_localities")
    if drop and os.path.exists(drop):
        g = g[~g["unique_id"].isin(pd.read_csv(drop)["unique_id"].astype(str))]
    return pd.DataFrame({"unique_id": g["unique_id"].values, "lon": g.geometry.x.values, "lat": g.geometry.y.values})


def ee_init(cfg):
    import ee

    ee.Initialize(project=str(require(cfg["earth_engine"]["project"], "earth_engine.project")))
    return ee


def buffer_batches(ee, cfg, locs):
    """Yield FeatureCollections of circular buffers, batch_size localities at a time."""
    n, r = cfg["earth_engine"]["batch_size"], cfg["buffer_km"] * 1000
    for i in range(0, len(locs), n):
        part = locs.iloc[i:i + n]
        yield ee.FeatureCollection([
            ee.Feature(ee.Geometry.Point([float(x), float(y)]).buffer(r), {"unique_id": u})
            for u, x, y in zip(part["unique_id"], part["lon"], part["lat"])
        ])


def reduce_to_table(ee, image, cfg, locs, reducer, scale, label):
    """Reduce an image over every locality buffer; returns a DataFrame with unique_id + one column per band."""
    rows = []
    for k, fc in enumerate(buffer_batches(ee, cfg, locs), start=1):
        out = image.reduceRegions(collection=fc, reducer=reducer, scale=scale, tileScale=4).getInfo()
        rows += [f["properties"] for f in out["features"]]
        print(f"  {label}: batch {k} ({len(rows):,} of {len(locs):,} localities)", flush=True)
    return pd.DataFrame(rows)
