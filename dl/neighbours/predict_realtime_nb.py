"""Real-time predictions of the transformer + neighbours runs: dl/predict_realtime.py (monthly) and
dl/weekly/predict_realtime_weekly.py (weekly), with the neighbour inputs also as known on each plan day.

    python dl/neighbours/predict_realtime_nb.py            --run results/dl/train2023_mining_nb10
    python dl/neighbours/predict_realtime_nb.py --weekly   --run results/weekly/dl/train2023_mining_nb10_4wk

Everything else is the base scripts' (imported, unchanged). The neighbour inputs (nb10_log_lag1, nb10_change) of the
history rows t-H .. t come from pipeline/neighbours/neighbour_features_realtime.py: the "as entered" predictions
use the counts entered by the plan day, the "with nowcast" ones the nowcast counts, for the neighbours as for the
locality's own cases. Final-input predictions are unchanged (and checked against the hold-out).
Writes <run>/realtime_<year>/All_predictions.csv.gz only; the page files are made with the page rebuild.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
SEC = Path.home() / "pixelMalariaBrazil_secrets"
NB = ("nb10_log_lag1", "nb10_change")


def nb_inputs(path, panel, xr_shape_window, dev):
    """Per target t: for each variant, (L, P, values [n, len(NB)]) to write into the tokens."""
    z = np.load(path)
    li_of = {u: i for i, u in enumerate(panel.ids)}
    keep = np.array([u in li_of for u in z["ids"]])
    L = np.array([li_of[u] for u in z["ids"][keep]])
    H = int(z["H"]); Wn = xr_shape_window
    P = Wn - H + np.arange(H + 1)                       # token positions of rows t-H .. t (target = Wn)
    LL = torch.from_numpy(np.repeat(L, H + 1)).to(dev); PP = torch.from_numpy(np.tile(P, len(L))).to(dev)
    return {int(t): {v: (LL, PP, z["x"][iv, j][keep].reshape(-1, len(NB)).astype(np.float32))
                     for iv, v in enumerate(z["variants"])} for j, t in enumerate(z["t"])}


def set_nb(xr, panel, d, dev):
    feats, scale = panel.meta["features"], panel.meta["scale"]
    L, P, v = d
    x = xr.clone()
    for k, f in enumerate(NB):
        sc = scale[f]
        a = v[:, k].astype(float)
        a = np.log1p(np.clip(a, 0, None)) if sc.get("log1p") else a
        ok = ~np.isnan(a)
        okt = torch.from_numpy(ok).to(dev)
        x[L[okt], P[okt], feats.index(f)] = torch.from_numpy(((a[ok] - sc["mean"]) / sc["sd"]).astype(np.float32)).to(dev).to(x.dtype)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weekly", action="store_true")
    ap.add_argument("--run", required=True)
    ap.add_argument("--year", type=int, default=2024)
    a = ap.parse_args()
    run, yr = Path(a.run), a.year
    if a.weekly:
        sys.path.insert(0, str(ROOT / "dl/weekly"))
        import predict_realtime_weekly as B
        model, panel, args = B.load(run)
        I = B.Inputs(panel, SEC / "realtime_weekly", yr)
        targets, per = I.TS, "week"
        nbf = SEC / f"realtime_weekly/neighbour_features_realtime_{yr}_4wk.npz"
    else:
        sys.path.insert(0, str(ROOT / "dl"))
        import predict_realtime as B
        model, panel, args = B.load_run(run, None, "auto")
        ti, yr = B.read_inputs(SEC / f"realtime/transformer_inputs_{yr}.csv.gz", panel)
        mr = pd.read_csv(SEC / f"realtime/mining_realtime_{yr}.csv.gz", dtype={"unique_id": str})
        li_of = {u: i for i, u in enumerate(panel.ids)}
        mr = mr[mr.unique_id.isin(li_of)].copy(); mr["li"] = mr.unique_id.map(li_of)
        targets, per = sorted(ti.t.unique()), "month"
        nbf = SEC / f"realtime/neighbour_features_realtime_{yr}.npz"
    dev = panel.device
    NBI = nb_inputs(nbf, panel, args["window"], dev)
    print(f"Neighbour inputs as known from {nbf}: {len(NBI)} targets")
    rows = []
    for t in targets:
        if a.weekly:
            m = B.Week(panel, I, t, args["window"]); fw = lambda xx, lc: B.forward(model, xx, lc, m.moy, m.st, m.lo, dev)  # noqa: E731
            idx = dict(year=int(panel.year[m.k]), week=int(panel.week[m.k]))
        else:
            m = B.Month(panel, ti, t, args["window"], mr); fw = lambda xx, lc: B.forward(model, m, xx, lc)  # noqa: E731
            idx = dict(year=yr, month=int(t - yr * 12))
        out = {}
        for name, xx, lc in [("final", m.x, m.lc),
                             ("rep", set_nb(m.xr, panel, NBI[int(t)]["rep"], dev), m.cases_tokens(m.case_rows.cases_rep)),
                             ("nc", set_nb(m.xr, panel, NBI[int(t)]["nc"], dev), m.cases_tokens(m.case_rows.cases_nc))]:
            lm, lp, ex = fw(xx, lc)
            out[name] = (lm.cpu().numpy(), torch.sigmoid(lp).cpu().numpy(), ex.cpu().numpy())
        rows.append(pd.DataFrame({"unique_id": panel.ids, **idx, "cases": m.y.cpu().numpy().astype(int),
                                  **{f"{k}_{n}": v for n, (e, p, x_) in out.items() for k, v in [("eta", e), ("p0", p), ("expected", x_)]}}))
        f_, r_, n_ = (out[k][2].sum() for k in ["final", "rep", "nc"])
        print(f"  {per} {t}: predicted cases  final {f_:8.0f}   as entered {r_:8.0f}   with nowcast {n_:8.0f}", flush=True)
    pr = pd.concat(rows, ignore_index=True)
    ho = pd.read_csv(run / f"holdout_{yr}/All_predictions.csv.gz", dtype={"unique_id": str})
    chk = pr.merge(ho[["unique_id", "year", per, "eta"]], on=["unique_id", "year", per])
    dif = np.abs(chk.eta_final - chk.eta)
    print(f"Check vs hold-out predictions: {len(chk):,} rows, |eta difference| median {np.median(dif):.4f}, "
          f"99th percentile {np.quantile(dif, .99):.4f}, correlation {np.corrcoef(chk.eta_final, chk.eta)[0, 1]:.5f}")
    od = run / f"realtime_{yr}"; od.mkdir(exist_ok=True)
    pr.to_csv(od / "All_predictions.csv.gz", index=False, float_format="%.6g")
    print(f"Wrote {od / 'All_predictions.csv.gz'}")


if __name__ == "__main__":
    main()
