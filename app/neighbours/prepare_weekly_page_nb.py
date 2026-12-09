"""app/weekly/prepare_weekly_page.py with the weekly pair with neighbours: INLA zinb2 + 4-week neighbours
(results/page/inla_zinb2_nb10_4wk_weekly, app/neighbours/zinb2_page_run.py) and transformer + 4-week neighbours.

    python app/neighbours/prepare_weekly_page_nb.py

Runs the base script unchanged, pointed at these runs, at the INLA real-time file with the neighbour terms
(inla_realtime_<yr>_zinb2_nb.csv.gz from app/neighbours/prepare_realtime_weekly_zinb2_nb.R) and at the comparison
files in results/page/compare_weekly (dl/neighbours/bootstrap_weekly_nb.py, nowcast_draws_weekly_nb.py), through
small folders of links (results/page/weekly_root, results/page/rtw_weekly). Then adds zinb2's per-row zero-
probability: the INLA run's p0 per locality-week and alpha (app_data.js), and its real-time p0 (realtime_mining.js).
Holds case counts: local only (app/weekly/build_public_weekly.py makes the public copy).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app/weekly"))
import prepare_weekly_page as P  # noqa: E402

PAGE = ROOT / "results/page"
INLA = PAGE / "inla_zinb2_nb10_4wk_weekly"
DL = ROOT / "results/weekly/dl/train2023_mining_nb10_4wk"
SEC_RT = Path("~/pixelMalariaBrazil_secrets/realtime_weekly").expanduser()


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    os.symlink(src, dst)


def main():
    shadow, rtw = PAGE / "weekly_root", PAGE / "rtw_weekly"
    link(ROOT / "app", shadow / "app")
    link(PAGE / "compare_weekly", shadow / "results/weekly")
    link(SEC_RT / f"inla_realtime_{P.YEAR}_zinb2_nb.csv.gz", rtw / f"inla_realtime_{P.YEAR}.csv.gz")
    link(SEC_RT / f"entered_share_{P.YEAR}.csv", rtw / f"entered_share_{P.YEAR}.csv")
    for f in ("explain_weekly.json", "explain_weekly_effects.npz"):
        if not (DL / f).exists():
            raise SystemExit(f"Missing {DL / f}: run dl/neighbours/explain_weekly_nb.py first")
    P.ROOT, P.OUT, P.RTW, P.INLA_DIR, P.DL_DIR = shadow, shadow / "app/data/weekly", rtw, INLA, DL
    P.LAB_I = "INLA zinb2 + mining + neighbours, weekly (fit to 2023)"
    P.LAB_D = "Transformer + mining + neighbours, weekly (fit to 2023)"
    P.main()

    # zinb2: per-row p0 (hindsight and real time) and alpha
    out = ROOT / "app/data/weekly"
    s = (out / "app_data.js").read_text(); d = json.loads(s[s.index("{"): s.rindex("}") + 1])
    ids = pd.read_csv(P.CODES, dtype={"unique_id": str}).sort_values("index").unique_id.tolist()
    li_of = {u: i for i, u in enumerate(ids)}; W = d["per"]; N = len(ids)

    def grid(df, col):
        g = np.full(N * W, np.nan)
        x = df[df.unique_id.isin(li_of)]
        g[x.unique_id.map(li_of).to_numpy() * W + x.week.to_numpy() - 1] = x[col].to_numpy(dtype=float)
        return g
    hp = pd.read_csv(INLA / "All_locality_hyperpar.csv")
    size = float(hp.loc[hp.term.str.startswith("size"), "0.5quant"].iloc[0])
    alpha = float(hp.loc[hp.term.str.contains("alpha"), "0.5quant"].iloc[0])

    def p0z(eta):
        mu = np.exp(eta); p = 1 - (mu / (1 + mu)) ** alpha
        return p + (1 - p) * (size / (size + mu)) ** size
    m = next(m for m in d["models"] if m["label"] == P.LAB_I)
    pi = pd.read_csv(INLA / f"holdout_{P.YEAR}/All_predictions.csv.gz", dtype={"unique_id": str})
    m["alpha"] = alpha
    m["years"][str(P.YEAR)]["p0"] = P.rnd(grid(pi, "p0"), dec=4)
    (out / "app_data.js").write_text("window.APP_DATA = " + json.dumps(d, separators=(",", ":"), allow_nan=False) + ";\n")
    ir = pd.read_csv(SEC_RT / f"inla_realtime_{P.YEAR}_zinb2_nb.csv.gz", dtype={"unique_id": str})
    s = (out / "realtime_mining.js").read_text(); r = json.loads(s[s.index("{"): s.rindex("}") + 1])
    r["p0nc"] = P.rnd(p0z(grid(ir, "eta_final") + grid(ir, "d_other") + grid(ir, "d_nc")), dec=4)
    r["p0raw"] = P.rnd(p0z(grid(ir, "eta_final") + grid(ir, "d_other") + grid(ir, "d_rep")), dec=4)
    (out / "realtime_mining.js").write_text("window.REALTIME_MINING = " + json.dumps(r, separators=(",", ":"), allow_nan=False) + ";\n")
    print(f"zinb2: alpha {alpha:.3f}, size {size:.3f}; per-row p0 added (hindsight and real time)")


if __name__ == "__main__":
    main()
