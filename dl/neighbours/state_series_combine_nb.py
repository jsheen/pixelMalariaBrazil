"""dl/state_series_combine.py for the page's models with neighbour inputs: one PDF per model, a page per state,
monthly left and weekly right. Reads the state_series_intervals.csv of dl/state_series.py (transformer runs) and
dl/state_series_inla.py (INLA zinb2 + neighbours fits); writes results/state_series_<model>_nb.pdf.
    python dl/neighbours/state_series_combine_nb.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dl"))
from state_series import page, state_order  # noqa: E402

R = ROOT / "results"
tr_end = json.loads((R / "dl/train2023_mining_nb10/state_series_args.json").read_text())["train_end"]
MODELS = {"transformer_nb": ("transformer + mining + neighbours", [R / "dl/train2023_mining_nb10",
                                                                  R / "weekly/dl/train2023_mining_nb10_4wk"], tr_end),
          "inla_nb": ("INLA zinb2 + mining + neighbours", [R / "holdout_2km/train2023_zinb2_nb10/caselags/mining",
                                                           R / "weekly/holdout_2km/train2023_fixrho_zinb2_nb10_4wk"], 2023)}
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
for name, (label, dirs, end) in MODELS.items():
    ds = [pd.read_csv(d / "state_series_intervals.csv").replace({"state": {"Amazônas": "Amazonas"}}) for d in dirs]
    out = R / f"state_series_{name}.pdf"
    with PdfPages(out) as pp:
        for st in state_order(ds[0]):
            page(ds, {"train_end": end}, pp, st, label)
    print(f"Wrote {out}")
