"""How much the nowcast's uncertainty moves each weekly model's plan (weekly copy of dl/nowcast_draws.py).

    python dl/weekly/nowcast_draws_weekly.py --inla results/weekly/holdout_2km/train2023_fixrho/holdout_2024 \
        --run results/weekly/dl/train2023_mining [--draws 50]

As the monthly version, by epi week: the missing cases of weeks t-26 .. t-1 are drawn instead of the page's single
nowcast (completeness F per state and target week from one random week of the previous year,
nowcast_completeness_draws_<year>.csv.gz; missing ~ NB(entered + 0.5, F); shared out multinomially in proportion to
entered + 0.5 x the 52-week mean), INLA updates its case-history terms, the transformer is re-run on each draw's case
tokens. Plans: each week the top X% of localities by expected cases. Per model and budget, over the 52 weeks:
overlap, robust, share (median, 5-95%), share_point, share_mean, as dl/nowcast_draws.py.
Writes results/weekly/nowcast_draws_<year>.csv (summary numbers only).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bootstrap_compare import BUDGETS, hurdle_mean_np  # noqa: E402
from compare import hyper                              # noqa: E402
from predict_realtime_weekly import Inputs, Week, forward, load  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent
RT = Path("~/pixelMalariaBrazil_secrets/realtime_weekly").expanduser()
F_MIN = 0.003


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inla", required=True)
    ap.add_argument("--run", default="results/weekly/dl/train2023_mining")
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--draws", type=int, default=50)
    ap.add_argument("--seed", type=int, default=324)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    model, panel, args = load(a.run)
    yr = a.year
    I = Inputs(panel, RT, yr)
    fd = pd.read_csv(RT / f"nowcast_completeness_draws_{yr}.csv.gz", dtype={"st": str})
    if fd.b.max() < a.draws:
        raise SystemExit(f"Only {fd.b.max()} completeness draws: rerun prepare_realtime_weekly.R with NOWCAST_DRAWS={a.draws}")
    ir = pd.read_csv(RT / f"inla_realtime_{yr}.csv.gz", dtype={"unique_id": str})
    size_i, p0_i = hyper(Path(a.inla).parent)
    li_of = {u: i for i, u in enumerate(panel.ids)}
    ir = ir[ir.unique_id.isin(li_of)].copy(); ir["li"] = ir.unique_id.map(li_of)
    weeks = I.TS; n_loc, n_w, D = panel.n_loc, len(weeks), a.draws
    wk_of_t = {t: k for k, t in enumerate(weeks)}

    def grid(df, col, key="week"):
        g = np.full((n_w, n_loc), np.nan)
        g[df[key].to_numpy() - 1, df.li.to_numpy()] = df[col].to_numpy(dtype=float)
        return g
    pt_i = hurdle_mean_np(np.exp(grid(ir, "eta_final") + grid(ir, "d_other") + grid(ir, "d_nc")), size_i, p0_i)
    dlp = pd.read_csv(Path(a.run) / f"realtime_{yr}/All_predictions.csv.gz", dtype={"unique_id": str})
    dlp["li"] = dlp.unique_id.map(li_of)
    pt_d = grid(dlp, "expected_nc")
    win = grid(ir, "window_cases")
    x1, x2, x3 = grid(ir, "x1"), grid(ir, "x2"), grid(ir, "x3")
    eta0 = grid(ir, "eta_final") + grid(ir, "d_other")
    B1, B2, B3 = (float(ir[c].iloc[0]) for c in ["B1", "B2", "B3"])
    # the page's 52-week mean with the nowcast, recovered from its change in log mu (d_nc)
    lnc = grid(ir, "lag_nc")
    PT_M52 = np.expm1((grid(ir, "d_nc") - B1 * (np.log1p(lnc) - x1) - B3 * ((lnc == 0) - x3)) / B2 + x2)

    ex = {"INLA + nowcast": np.empty((D, n_w, n_loc), np.float32), "Transformer + nowcast": np.empty((D, n_w, n_loc), np.float32)}
    miss_tot = np.zeros((D, n_w))
    t0 = time.time()
    for t in weeks:
        k = wk_of_t[t]
        w = Week(panel, I, t, args["window"])
        cr = w.case_rows
        rep = cr.cases_rep.to_numpy(float); nc_pt = cr.cases_nc.to_numpy(float)
        st = cr.unique_id.str[:2].to_numpy(); li = cr.li.to_numpy()
        wt = rep + 0.5 * cr.m52rep.to_numpy(float)
        groups = pd.DataFrame({"st": st, "u": cr.u.to_numpy()}).groupby(["st", "u"]).indices
        F_t = fd[fd.t == t].set_index(["st", "u", "b"]).F
        lastmask = cr.u.to_numpy() == t - 1
        pt_sum26 = np.bincount(li, weights=nc_pt, minlength=n_loc)   # the page nowcast's counts, weeks t-26 .. t-1
        for b in range(1, D + 1):
            nc = rep.copy()
            for (s_, u_), ix in groups.items():
                # a few sampled weeks had (almost) nothing in by Monday (holidays): F floored just under the smallest seen above 0
                F = max(F_t.get((s_, int(u_), b), 1.0), F_MIN)
                ws = wt[ix].sum()
                if F >= 1 or ws <= 0:
                    continue
                n_miss = rng.negative_binomial(rep[ix].sum() + 0.5, F)
                if n_miss:
                    nc[ix] += rng.multinomial(n_miss, wt[ix] / ws)
                if int(u_) == t - 1:
                    miss_tot[b - 1, k] += n_miss
            lag = np.zeros(n_loc); lag[li[lastmask]] = nc[lastmask]
            # 52-week mean with the drawn counts: page's real-time mean, minus the page nowcast's last 26 weeks, plus the draw's
            m52d = np.maximum(PT_M52[k] + (np.bincount(li, weights=nc, minlength=n_loc) - pt_sum26) / 52, 0)
            dcase = B1 * (np.log1p(lag) - x1[k]) + B2 * (np.log1p(m52d) - x2[k]) + B3 * ((lag == 0) - x3[k])
            ex["INLA + nowcast"][b - 1, k] = hurdle_mean_np(np.exp(eta0[k] + dcase), size_i, p0_i)
            _, _, e = forward(model, w.xr, w.cases_tokens(nc), w.moy, w.st, w.lo, panel.device)
            ex["Transformer + nowcast"][b - 1, k] = e.cpu().numpy()
        print(f"  {yr}-W{k + 1:02d}: missing cases last week, page nowcast {nc_pt[lastmask].sum() - rep[lastmask].sum():6.0f}; "
              f"draws median {np.median(miss_tot[:, k]):6.0f} (5-95% {np.quantile(miss_tot[:, k], .05):.0f} to "
              f"{np.quantile(miss_tot[:, k], .95):.0f})   [{time.time() - t0:.0f}s]", flush=True)

    tie = rng.random((n_w, n_loc))
    total = np.nansum(win)

    def plan(score, B):
        sel = np.zeros((n_w, n_loc), bool)
        for i in range(n_w):
            ok = ~np.isnan(score[i]); kk = int(np.ceil(B * ok.sum()))
            o = np.lexsort((-tie[i], -np.nan_to_num(score[i], nan=-np.inf)))[:kk]
            sel[i, o] = True
        return sel

    rows = []
    for name, point in [("INLA + nowcast", pt_i), ("Transformer + nowcast", pt_d)]:
        E = ex[name]
        for B in BUDGETS:
            P0 = plan(point, B)
            Pb = np.stack([plan(E[b], B) for b in range(D)])
            freq = Pb.mean(0)
            ov = (Pb & P0).sum((1, 2)) / P0.sum()
            sh = np.array([np.nansum(win[Pb[b]]) for b in range(D)]) / total
            rows.append({"model": name, "budget": B,
                         "overlap_med": np.median(ov), "overlap_lo": np.quantile(ov, .05), "overlap_hi": np.quantile(ov, .95),
                         "robust": (freq[P0] >= 0.9).mean(),
                         "share_point": np.nansum(win[P0]) / total, "share_mean": np.nansum(win[plan(E.mean(0), B)]) / total,
                         "share_med": np.median(sh), "share_lo": np.quantile(sh, .05), "share_hi": np.quantile(sh, .95)})
    res = pd.DataFrame(rows); res["draws"] = D
    pd.set_option("display.width", 220)
    print("\n" + res.drop(columns="draws").round(3).to_string(index=False))
    out = ROOT / f"results/weekly/nowcast_draws_{yr}.csv"
    res.to_csv(out, index=False)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
