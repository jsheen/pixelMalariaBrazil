"""Copy of dl/nowcast_draws.py for the page's pair with neighbours (INLA zinb2 + neighbours, transformer + neighbours):
    python dl/neighbours/nowcast_draws_nb.py --inla results/page/inla_zinb2_nb10_monthly/holdout_2024 \
        --run results/dl/train2023_mining_nb10 --out results/page/compare_monthly/nowcast_draws_2024_mining.csv
Changes: each draw's counts also redo the neighbour inputs (cases within 10 km, last month and its change), for
INLA's neighbour terms and the transformer's neighbour inputs of the months t-11 .. t (earlier ones use final counts);
INLA's expected count is zinb2's (dl/neighbours/zinb2_patch.py); reads inla_realtime_<year>_zinb2_nb.csv.gz.

How much the nowcast's uncertainty moves each model's targeting plan.

    python dl/nowcast_draws.py --inla results/holdout_2km/train2023/caselags/holdout_2024 [--draws 50]

The page's real-time plans use one nowcast: its best guess of the cases not yet entered by the 10th. Here the
missing cases are drawn instead, and both models predict on each draw:
  - completeness F: per state and target month, the delays of one random month of the previous year
    (app/prepare_realtime_data.R, nowcast_completeness_draws_<year>.csv.gz), so reporting speed varies as it did
  - missing cases per state and month: negative binomial with size = entered + 0.5 and probability F, whose mean,
    (entered + 0.5)(1 - F)/F, is the page's nowcast
  - which localities they belong to: multinomial, in proportion to entered + 0.5 x the 12-month mean (the
    page's shares), so whole cases go to some localities, instead of fractions to all
INLA uses its fitted case-history terms (the change in log mu, as the page); the transformer is re-run on each
draw's case tokens (dl/predict_realtime.py). Plans: each month, the top X% of localities by expected cases.
Per model and budget, over the 12 months:
  overlap       share of the page's plan (one nowcast) also chosen in a draw's plan (median, 5-95% over draws)
  robust        share of the page's plan chosen in at least 90% of draws
  share         share of the year's planning-window cases reached by a draw's plan (median, 5-95%)
  share_point   the page's plan; share_mean: ranking by expected cases averaged over the draws
Writes results/dl/nowcast_draws_<year>.csv (summary numbers only). With the runs that have mining
(--inla .../caselags/mining/holdout_2024 --run results/dl/train2023_mining), the real-time files of those runs
(inla_realtime_<year>_mining.csv.gz, the Alerta mining inputs as known) and results/dl/nowcast_draws_<year>_mining.csv.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bootstrap_compare import BUDGETS, hurdle_mean_np  # noqa: E402
from compare import hyper  # noqa: E402
from predict_realtime import Month, forward, load_run, read_inputs  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dl/neighbours"))
from predict_realtime_nb import nb_inputs, set_nb  # noqa: E402
from zinb2_patch import zinb2_params  # noqa: E402
SEC = Path("~/pixelMalariaBrazil_secrets").expanduser()
RT = Path("~/pixelMalariaBrazil_secrets/realtime").expanduser()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inla", required=True, help="INLA hold-out folder (its parent has the hyperparameters)")
    ap.add_argument("--run", default=ROOT / "results/dl/train2023")
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--draws", type=int, default=50)
    ap.add_argument("--seed", type=int, default=324)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    model, panel, args = load_run(a.run, None, a.device)
    ti, yr = read_inputs(RT / f"transformer_inputs_{a.year}.csv.gz", panel)
    mining = "mine_alerta_w10" in panel.meta["features"]
    sfx = "_mining" if mining else ""
    mr = None
    if mining:
        mr = pd.read_csv(RT / f"mining_realtime_{yr}.csv.gz", dtype={"unique_id": str})
        mr = mr[mr.unique_id.isin(set(panel.ids))].copy()
        mr["li"] = mr.unique_id.map({u: i for i, u in enumerate(panel.ids)})
    fd = pd.read_csv(RT / f"nowcast_completeness_draws_{yr}.csv.gz", dtype={"st": str})
    if fd.b.max() < a.draws:
        raise SystemExit(f"Only {fd.b.max()} completeness draws: rerun prepare_realtime_data.R with NOWCAST_DRAWS={a.draws}")
    ir = pd.read_csv(RT / f"inla_realtime_{yr}_zinb2_nb.csv.gz", dtype={"unique_id": str})
    size_i, alpha_i = zinb2_params(Path(a.inla).parent); p0_i = None
    zmean = lambda mu, s_, _p: mu * (mu / (1 + mu)) ** alpha_i      # noqa: E731  zinb2's E[Y]
    # neighbours within 10 km, over the panel's localities
    pr_ = pd.read_csv(SEC / "neighbour_pairs_10km.csv", dtype={"unique_id": str, "neighbour_id": str})
    lo_ = {u: i for i, u in enumerate(panel.ids)}
    pr_ = pr_[pr_.unique_id.isin(lo_) & pr_.neighbour_id.isin(lo_)]
    pa, pb = pr_.unique_id.map(lo_).to_numpy(), pr_.neighbour_id.map(lo_).to_numpy()   # pair (locality, neighbour)
    NBI = nb_inputs(RT / f"neighbour_features_realtime_{yr}.npz", panel, args["window"], panel.device)
    zn = np.load(RT / f"neighbour_features_realtime_{yr}.npz")
    H_ = int(zn["H"]); znl = {u: i for i, u in enumerate(zn["ids"])}
    zrow = np.array([znl.get(u, -1) for u in panel.ids])
    if not set(zn["ids"]) <= set(panel.ids) or list(zn["t"]) != sorted(zn["t"]):
        raise SystemExit("as-known neighbour file doesn't match the panel")
    li_of = {u: i for i, u in enumerate(panel.ids)}
    ir["li"] = ir.unique_id.map(li_of)
    months = sorted(ti.t.unique())
    n_loc, n_m, D = panel.n_loc, len(months), a.draws

    # point (page) predictions and planning-window cases, as [month, locality]
    def grid(df, col):
        g = np.full((n_m, n_loc), np.nan)
        g[df.month.to_numpy() - 1, df.li.to_numpy()] = df[col].to_numpy(dtype=float)
        return g
    pt_i = zmean(np.exp(grid(ir, "eta_final") + grid(ir, "d_other") + grid(ir, "d_nc")), size_i, p0_i)
    dlp = pd.read_csv(Path(a.run) / f"realtime_{yr}/All_predictions.csv.gz", dtype={"unique_id": str})
    dlp["li"] = dlp.unique_id.map(li_of)
    pt_d = grid(dlp, "expected_nc")
    win = grid(ir, "window_cases")
    x1, x2, x3 = grid(ir, "x1"), grid(ir, "x2"), grid(ir, "x3")
    eta0 = grid(ir, "eta_final") + grid(ir, "d_other")
    B1, B2, B3 = (float(ir[c].iloc[0]) for c in ["B1", "B2", "B3"])
    Bn1, Bn2, n1m, n1s, n2m, n2s = (float(ir[c].iloc[0]) for c in ["Bn1", "Bn2", "n1_mean", "n1_sd", "n2_mean", "n2_sd"])
    nb1nc, nb2nc, dnbnc = grid(ir, "nb1_nc"), grid(ir, "nb2_nc"), grid(ir, "d_nb_nc")

    ex = {"INLA + nowcast": np.empty((D, n_m, n_loc), np.float32), "Transformer + nowcast": np.empty((D, n_m, n_loc), np.float32)}
    miss_tot = np.zeros((D, n_m))
    t0 = time.time()
    for k, t in enumerate(months):
        m = Month(panel, ti, t, args["window"], mr)
        cr = m.case_rows                                         # rows: locality x the 12 months before t
        rep = cr.cases_rep.to_numpy(float)
        st = cr.unique_id.str[:2].to_numpy()
        li = cr.li.to_numpy()
        m12 = cr.groupby("li").cases_rep.transform("mean").to_numpy()
        w = rep + 0.5 * m12
        groups = pd.DataFrame({"st": st, "u": cr.u.to_numpy()}).groupby(["st", "u"]).indices   # (state, month) -> rows
        F_t = fd[fd.t == t].set_index(["st", "u", "b"]).F
        lastmask = cr.u.to_numpy() == t - 1
        for b in range(1, D + 1):
            nc = rep.copy()
            for (s_, u_), ix in groups.items():
                F = F_t.get((s_, int(u_), b), 1.0)
                ws = w[ix].sum()
                if F >= 1 or ws <= 0:
                    continue
                n_miss = rng.negative_binomial(rep[ix].sum() + 0.5, F)
                if n_miss:
                    nc[ix] += rng.multinomial(n_miss, w[ix] / ws)
                if int(u_) == t - 1:
                    miss_tot[b - 1, k] += n_miss
            # INLA: case-history terms from the drawn counts
            lag = np.zeros(n_loc); lag[li[lastmask]] = nc[lastmask]
            m12d = np.bincount(li, weights=nc, minlength=n_loc) / np.maximum(np.bincount(li, minlength=n_loc), 1)
            dcase = B1 * (np.log1p(lag) - x1[k]) + B2 * (np.log1p(m12d) - x2[k]) + B3 * ((lag == 0) - x3[k])
            # neighbour sums of the drawn counts, months t-12 .. t-1 (columns 0..11); S(t-13) from the as-known file
            NC = np.zeros((n_loc, 12)); NC[li, cr.u.to_numpy() - (t - 12)] = nc
            S = np.zeros_like(NC); np.add.at(S, pa, NC[pb])
            f0 = np.where(zrow >= 0, zn["x"][1, k, np.maximum(zrow, 0), 0, 0].astype(float), 0.0)   # row t-12: log1p S(t-13)
            L = np.log1p(np.concatenate([np.expm1(f0)[:, None], S], 1))          # log1p S, months t-13 .. t-1
            n1d, n2d = L[:, -1], L[:, -1] - L[:, -2]
            dnb = Bn1 * ((n1d - n1m) / n1s - (nb1nc[k] - n1m) / n1s) + Bn2 * ((n2d - n2m) / n2s - (nb2nc[k] - n2m) / n2s)
            ex["INLA + nowcast"][b - 1, k] = zmean(np.exp(eta0[k] + dcase + dnbnc[k] + np.nan_to_num(dnb)), size_i, p0_i)
            # transformer: re-run on the drawn case tokens and the neighbour inputs of rows t-11 .. t from the draw
            Lp, Pp, v = NBI[int(t)]["nc"]
            vv = v.reshape(-1, H_ + 1, 2).copy()                               # [app locality, row t-12 .. t, feat]
            ok = zrow >= 0
            vv[zrow[ok], 1:, 0] = L[ok, 1:]; vv[zrow[ok], 1:, 1] = L[ok, 1:] - L[ok, :-1]
            xd = set_nb(m.xr, panel, (Lp, Pp, vv.reshape(-1, 2)), panel.device)
            _, _, e = forward(model, m, xd, m.cases_tokens(nc))
            ex["Transformer + nowcast"][b - 1, k] = e.cpu().numpy()
        print(f"  {yr}-{t - yr * 12:02d}: missing cases last month, page nowcast {cr[lastmask].cases_nc.sum() - rep[lastmask].sum():6.0f}; "
              f"draws median {np.median(miss_tot[:, k]):6.0f} (5-95% {np.quantile(miss_tot[:, k], .05):.0f} to "
              f"{np.quantile(miss_tot[:, k], .95):.0f})   [{time.time() - t0:.0f}s]", flush=True)

    # plans
    tie = rng.random((n_m, n_loc))
    total = np.nansum(win)

    def plan(score, B):
        """Boolean [month, locality]: top ceil(B * n) by score each month (random ties)."""
        sel = np.zeros((n_m, n_loc), bool)
        kk = int(np.ceil(B * n_loc))
        for i in range(n_m):
            o = np.lexsort((-tie[i], -np.nan_to_num(score[i], nan=-1)))[:kk]
            sel[i, o] = True
        return sel

    rows = []
    for name, point in [("INLA + nowcast", pt_i), ("Transformer + nowcast", pt_d)]:
        E = ex[name]
        mean_plan_score = E.mean(0)
        for B in BUDGETS:
            P0 = plan(point, B)
            Pb = np.stack([plan(E[b], B) for b in range(D)])
            freq = Pb.mean(0)
            ov = (Pb & P0).sum((1, 2)) / P0.sum()
            sh = np.array([np.nansum(win[Pb[b]]) for b in range(D)]) / total
            r = {"model": name, "budget": B,
                 "overlap_med": np.median(ov), "overlap_lo": np.quantile(ov, .05), "overlap_hi": np.quantile(ov, .95),
                 "robust": (freq[P0] >= 0.9).mean(),
                 "share_point": np.nansum(win[P0]) / total, "share_mean": np.nansum(win[plan(mean_plan_score, B)]) / total,
                 "share_med": np.median(sh), "share_lo": np.quantile(sh, .05), "share_hi": np.quantile(sh, .95)}
            rows.append(r)
    res = pd.DataFrame(rows)
    res["draws"] = D
    pd.set_option("display.width", 220)
    print("\n" + res.drop(columns="draws").round(3).to_string(index=False))
    out = Path(a.out)
    res.to_csv(out, index=False)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
