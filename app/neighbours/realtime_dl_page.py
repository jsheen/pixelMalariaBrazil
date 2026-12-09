"""app/data/realtime_dl_mining.js from a transformer run's real-time predictions (dl/neighbours/predict_realtime_nb.py),
in the format dl/predict_realtime.py writes it.   python app/neighbours/realtime_dl_page.py --run results/dl/train2023_mining_nb10
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dl"))
from predict_realtime import app_ids  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--year", type=int, default=2024)
a = ap.parse_args()
pr = pd.read_csv(ROOT / a.run / f"realtime_{a.year}/All_predictions.csv.gz", dtype={"unique_id": str})
ids = app_ids(ROOT / "app/data/app_data.js"); N = len(ids)
j = pd.Series(range(N), index=ids).reindex(pr.unique_id).to_numpy(); keep = ~np.isnan(j)
jj = j[keep].astype(int) * 12 + pr.month.to_numpy()[keep] - 1


def arr(v, dig):
    a_ = np.full(N * 12, np.nan); a_[jj] = np.round(v[keep], dig)
    return [None if np.isnan(z) else float(z) for z in a_]


s = (ROOT / "app/data/app_data.js").read_text()
labs = [m["label"] for m in json.loads(s[s.index("{"): s.rindex("}") + 1])["models"]]
label = next(l for l in labs if "transformer" in l.lower() and "mining" in l.lower())
res = {"label": label, "year": a.year, "created": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
       "dnc": arr(pr.eta_nc.to_numpy() - pr.eta_final.to_numpy(), 4), "draw": arr(pr.eta_rep.to_numpy() - pr.eta_final.to_numpy(), 4),
       "p0nc": arr(pr.p0_nc.to_numpy(), 4), "p0raw": arr(pr.p0_rep.to_numpy(), 4)}
fo = ROOT / "app/data/realtime_dl_mining.js"
fo.write_text("window.REALTIME_DL_MINING = " + json.dumps(res, separators=(",", ":")) + ";\n")
print(f"Wrote {fo} ({fo.stat().st_size / 1e6:.1f} MB) for '{label}', {keep.sum():,} locality-months")
