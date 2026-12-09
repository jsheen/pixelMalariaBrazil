"""One PDF per model with the monthly and weekly state series: one page per state, monthly left and weekly right.

    python dl/state_series_combine.py
Reads the state_series_intervals.csv files of dl/state_series.py (transformer) and dl/state_series_inla.py (INLA);
writes results/state_series_<model>.pdf. Add --zinb2 for the INLA zeroinflatednbinomial2 refits (cluster/zinb2).
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from state_series import page, state_order  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zinb2", action="store_true")
    z = ap.parse_args().zinb2
    tr_end = json.loads((R / "dl/train2023_mining/state_series_args.json").read_text())["train_end"]
    models = {"transformer": ("transformer + mining", [R / "dl/train2023_mining", R / "weekly/dl/train2023_mining"], tr_end),
              "inla": ("INLA case lags + mining", [R / "holdout_2km/train2023/caselags/mining",
                                                   R / "weekly/holdout_2km/train2023_fixrho"], 2023)}
    if z:
        models = {"inla_zinb2": ("INLA case lags + mining, zinb2", [R / "holdout_2km/train2023_zinb2/caselags/mining",
                                                                    R / "weekly/holdout_2km/train2023_fixrho_zinb2"], 2023)}
    from matplotlib.backends.backend_pdf import PdfPages
    for name, (label, dirs, end) in models.items():
        ds = [pd.read_csv(d / "state_series_intervals.csv").replace({"state": {"Amazônas": "Amazonas"}}) for d in dirs]
        out = R / f"state_series_{name}.pdf"
        with PdfPages(out) as pp:
            for st in state_order(ds[0]):
                page(ds, {"train_end": end}, pp, st, label)
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()
