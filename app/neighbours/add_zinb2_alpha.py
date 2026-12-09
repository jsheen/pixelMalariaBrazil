"""Adds alpha (zeroinflatednbinomial2) to the INLA zinb2 runs in app_data.js, for the page's p0Fit.
    python app/neighbours/add_zinb2_alpha.py [--weekly]     (after prepare_app_data.R / prepare_weekly_page.py)
A run is zinb2 when its source folder's All_locality_hyperpar.csv has an alpha row.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser(); ap.add_argument("--weekly", action="store_true"); a = ap.parse_args()
f = ROOT / ("app/data/weekly/app_data.js" if a.weekly else "app/data/app_data.js")
s = f.read_text(); head, body = s[:s.index("{")], s[s.index("{"):s.rindex("}") + 1]
d = json.loads(body)
for m in d["models"]:
    src = m.get("sources") or []
    hp = Path(src[0]).parent / "All_locality_hyperpar.csv" if src else None
    if hp and hp.exists():
        h = pd.read_csv(hp); r = h[h.term.str.contains("alpha")]
        if len(r):
            m["alpha"] = float(r["0.5quant"].iloc[0]); print(f"{m['label']}: alpha {m['alpha']:.4f}")
f.write_text(head + json.dumps(d, separators=(",", ":")) + s[s.rindex("}") + 1:])
