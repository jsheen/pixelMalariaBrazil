"""The spatial graph of the INLA models (symmetric k nearest neighbours, k = 6) on the current localities, and what other
values of k would give. Describes the graph only: no model is fitted.   python analysis/graph_check_current.py
-> results/graph_checks/graph_check_current.csv   (older set and per-state maps: src/data/2_checkNeighborGraph.R)
"""
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cases_matrix import ROOT, load  # noqa: E402

d = load()
p = gpd.GeoSeries(gpd.points_from_xy(d["lon"], d["lat"]), crs=4326).to_crs(5880)      # the models' projection
xy = np.c_[p.x, p.y] / 1000
n, rows = len(xy), []
for k in (4, 5, 6, 7, 8, 10):
    j = cKDTree(xy).query(xy, k + 1)[1]
    nb = np.array([[x for x in r if x != i][:k] for i, r in enumerate(j)])             # never itself, also at shared coordinates
    A = sparse.csr_matrix((np.ones(n * k), (np.repeat(np.arange(n), k), nb.ravel())), (n, n))
    A = ((A + A.T) > 0).tocoo()
    deg = np.bincount(A.row, minlength=n)
    km = np.hypot(*(xy[A.row] - xy[A.col]).T)
    nc, lab = connected_components(A)
    far = np.zeros(n); np.maximum.at(far, A.row, km)
    rows.append(dict(k=k, localities=n, min_nb=deg.min(), median_nb=np.median(deg), mean_nb=deg.mean(), max_nb=deg.max(), groups=nc,
                     largest_group=np.bincount(lab).max(), median_km=np.median(km), p90_km=np.quantile(km, .9), max_km=km.max(),
                     localities_with_link_over_100km=int((far > 100).sum())))
r = pd.DataFrame(rows).round(1)
r.to_csv(ROOT / "results/graph_checks/graph_check_current.csv", index=False)
print(r.to_string(index=False))
