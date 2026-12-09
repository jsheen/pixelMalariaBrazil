"""Pairs of localities within 10 km of each other (true positions), for the neighbour inputs (neighbour_features.py).

    python pipeline/neighbours/neighbour_pairs.py     -> ~/pixelMalariaBrazil_secrets/neighbour_pairs_10km.csv
Positions: shapefile/locs_sf (the points the models' spatial graph uses); localities with coordinate errors
(dropped_localities_coords.csv) are left out, as in every model. Distances on a local equirectangular projection.
"""
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

SEC = Path.home() / "pixelMalariaBrazil_secrets"
RADIUS_KM = 10


def main():
    x = gpd.read_file(SEC / "shapefile/locs_sf/locs_sf.shp")[["unique_id", "geometry"]]
    drop = set(pd.read_csv(SEC / "dropped_localities_coords.csv", dtype={"unique_id": str}).unique_id)
    x = x[~x.unique_id.astype(str).isin(drop)].drop_duplicates("unique_id").reset_index(drop=True)
    lat, lon = x.geometry.y.to_numpy(), x.geometry.x.to_numpy()
    c = np.cos(np.deg2rad(lat.mean()))
    xy = np.c_[np.deg2rad(lon) * 6371 * c, np.deg2rad(lat) * 6371]
    D = cKDTree(xy).sparse_distance_matrix(cKDTree(xy), RADIUS_KM, output_type="coo_matrix")
    k = D.row != D.col
    ids = x.unique_id.astype(str).to_numpy()
    out = pd.DataFrame({"unique_id": ids[D.row[k]], "neighbour_id": ids[D.col[k]], "km": D.data[k].round(3)})
    out.to_csv(SEC / f"neighbour_pairs_{RADIUS_KM}km.csv", index=False)
    n = out.groupby("unique_id").size().reindex(ids, fill_value=0)
    print(f"{len(ids):,} localities, {len(out):,} ordered pairs within {RADIUS_KM} km; neighbours per locality: "
          f"median {n.median():.0f}, none for {(n == 0).mean():.0%}")


if __name__ == "__main__":
    main()
