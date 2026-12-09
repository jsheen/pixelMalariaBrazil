"""The predicted period's row of the as-known neighbour inputs (pipeline/neighbours/neighbour_features_realtime.py),
as CSV for the R real-time scripts: unique_id, t, nb1_rep, nb2_rep, nb1_nc, nb2_nc (nb1 = nb10_log_lag1,
nb2 = nb10_change).   python app/neighbours/nb_target_rows.py [--weekly]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEC = Path.home() / "pixelMalariaBrazil_secrets"
ap = argparse.ArgumentParser(); ap.add_argument("--weekly", action="store_true"); a = ap.parse_args()
f = SEC / ("realtime_weekly/neighbour_features_realtime_2024_4wk.npz" if a.weekly else "realtime/neighbour_features_realtime_2024.npz")
z = np.load(f); H = int(z["H"]); x = z["x"][:, :, :, H, :].astype(np.float64)     # [variant, target, loc, feat]
n, T = len(z["ids"]), len(z["t"])
d = pd.DataFrame({"unique_id": np.tile(z["ids"], T), "t": np.repeat(z["t"], n)})
for iv, v in enumerate(z["variants"]):
    for k in range(2):
        d[f"nb{k + 1}_{v}"] = x[iv, :, :, k].ravel().round(4)
o = f.with_name(f.stem + "_target.csv.gz"); d.to_csv(o, index=False); print("Wrote", o, len(d))
