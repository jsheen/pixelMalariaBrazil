"""Weekly transformer predictions for each epi week of the hold-out year redone with what was known on the plan day
(weekly copy of dl/predict_realtime.py).

    python dl/weekly/predict_realtime_weekly.py --run results/weekly/dl/train2023_mining \
        --inputs ~/pixelMalariaBrazil_secrets/realtime_weekly

The trained model is kept; its inputs are replaced token by token with app/weekly/prepare_realtime_weekly.R's files:
  transformer_cases_<yr>       cases of weeks t-26 .. t-1 as entered by the plan day ("rep") or with the nowcast ("nc");
                               locality-weeks not listed have no cases either way; earlier weeks keep their final counts
  transformer_layers_<yr>      tokens in epi year yr: forest area and population from the yr-1 maps, latest edge change
  transformer_defo_<yr>        tokens in epi year yr: deforestation from the Alerta alerts published by the plan day
                               (not listed: none known, so zero)
  mining_realtime_lookback_<yr> (pipeline/weekly/mining_realtime_lookback.py) Alerta illegal mining as known by then,
                               tokens t-104 .. t, where it differs from the final input
Each target week is predicted three ways: final inputs (as in the hold-out), rep and nc.
Writes RUN/realtime_<yr>/All_predictions.csv.gz (unique_id, year, week, cases, eta/p0/expected _final/_rep/_nc): local.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from train_weekly import WeeklyForecaster, WeeklyPanel   # noqa: E402
import train as T                                     # noqa: E402
from model import hurdle_mean                         # noqa: E402

DEFO = ["primary_prop_lag1", "secondary_prop_lag1", "deforestation_change_52wk_period_primary"]
LAYERS = ["forest_area_prop", "population", "edge_change_lag1"]
WEEK_REF = pd.Timestamp("2000-01-02")


@torch.no_grad()
def forward(model, x, lc, moy, st, lo, dev, bs=4096):
    lm, lp = [], []
    for i in range(0, x.shape[0], bs):
        s = slice(i, i + bs)
        with T.autocast(dev):
            a_, b_ = model(x[s], lc[s], moy[s], st[s], lo[s])
        lm.append(a_.float()); lp.append(b_.float())
    lm, lp = torch.cat(lm), torch.cat(lp)
    return lm, lp, hurdle_mean(lm, lp, model.log_size.detach().float())


class Inputs:
    """The real-time input files (app/weekly/prepare_realtime_weekly.R, pipeline/weekly/mining_realtime_lookback.py)."""

    def __init__(self, panel, inp, yr):
        li_of = {u: i for i, u in enumerate(panel.ids)}

        def read(name):
            d = pd.read_csv(inp / f"{name}_{yr}.csv.gz", dtype={"unique_id": str})
            d = d[d.unique_id.isin(li_of)].copy(); d["li"] = d.unique_id.map(li_of)
            return d
        self.cs, self.ly, self.df, self.mr = (read(n) for n in ("transformer_cases", "transformer_layers", "transformer_defo",
                                                                "mining_realtime_lookback"))
        self.TS = sorted(self.ly.u.unique())
        starts = [pd.Timestamp(f"{y}-01-04") for y in panel.year]     # panel index of each global week index
        gidx = [((s - pd.Timedelta(days=(s.dayofweek + 1) % 7)) - WEEK_REF).days // 7 + (w - 1) for s, w in zip(starts, panel.week)]
        self.p_of = {int(g): k for k, g in enumerate(gidx)}
        print(f"Inputs: {len(self.cs):,} case rows, {len(self.ly):,} layer rows, {len(self.df):,} deforestation rows, "
              f"{len(self.mr):,} mining rows")


class Week:
    """Target week t for every locality: final inputs (x, lc), real-time covariates (xr), and cases_tokens(v), which
    puts counts v (aligned with self.case_rows) into the case tokens of weeks t-26 .. t-1."""

    def __init__(self, panel, I, t, Wn):
        dev = panel.device; feats, scale = panel.meta["features"], panel.meta["scale"]
        loc = torch.arange(panel.n_loc, device=dev)
        (x, self.lc, self.moy, self.st, self.lo), self.y = panel.batch(loc, torch.full_like(loc, I.p_of[t]))
        self.x = x.float(); xr = self.x.clone(); self.device = dev; self.k = I.p_of[t]

        def zs(f, v):
            sc = scale[f]; v = np.asarray(v, dtype=float)
            v = np.log1p(np.clip(v, 0, None)) if sc["log1p"] else v
            return torch.from_numpy(((v - sc["mean"]) / sc["sd"]).astype(np.float32)).to(dev)
        T_ = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev)   # noqa: E731
        lt = I.ly[I.ly.u <= t]; L_, P_ = T_(lt.li.values), T_((lt.u - t + Wn).values)
        for f in LAYERS:                                     # yearly layers of the tokens of epi year yr up to t
            ok = lt[f].notna().values
            xr[L_[ok], P_[ok], feats.index(f)] = zs(f, lt[f].values[ok])
        pos = torch.tensor([u - t + Wn for u in I.TS if u <= t], device=dev)
        for f in DEFO:                                       # deforestation: none known unless listed
            xr[:, pos, feats.index(f)] = zs(f, [0.0])[0]
        dt = I.df[I.df.t == t]; Ld, Pd = T_(dt.li.values), T_((dt.u - t + Wn).values)
        for f in DEFO:
            xr[Ld, Pd, feats.index(f)] = zs(f, dt[f].values)
        mt = I.mr[(I.mr.t == t) & (I.mr.u >= t - Wn)]; Lm, Pm = T_(mt.li.values), T_((mt.u - t + Wn).values)
        for f in [c for c in mt.columns if c.startswith("mine_alerta_")]:
            xr[Lm, Pm, feats.index(f)] = zs(f, mt[f].values)
        self.xr = xr
        self.case_rows = I.cs[I.cs.t == t]
        self._L, self._P = T_(self.case_rows.li.values), T_((self.case_rows.u - t + Wn).values)

    def cases_tokens(self, v):
        lc = self.lc.clone()
        lc[self._L, self._P] = torch.from_numpy(np.log1p(np.asarray(v, dtype=np.float32))).to(self.device)
        return lc


def load(run, panel_path=None):
    ck = torch.load(Path(run) / "model.pt", map_location="cpu", weights_only=False)
    args = ck["args"]; dev = T.pick_device("auto")
    panel = WeeklyPanel(Path(panel_path or args["panel"]).expanduser(), args["window"], dev)
    model = WeeklyForecaster(panel.n_feat, panel.n_loc, int(panel.state.max()) + 1, window=args["window"], d=args["d"],
                             heads=args["heads"], layers=args["layers"], loc_dim=args["loc_dim"], dropout=args["dropout"])
    model.load_state_dict(ck["state_dict"]); model.to(dev).eval()
    return model, panel, args


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/weekly/dl/train2023_mining")
    ap.add_argument("--panel", default=None)
    ap.add_argument("--inputs", default="~/pixelMalariaBrazil_secrets/realtime_weekly")
    ap.add_argument("--year", type=int, default=2024)
    a = ap.parse_args()
    run, yr = Path(a.run), a.year
    model, panel, args = load(run, a.panel)
    I = Inputs(panel, Path(a.inputs).expanduser(), yr)
    rows = []
    for t in I.TS:
        w = Week(panel, I, t, args["window"])
        out = {}
        for name, xx, lc in [("final", w.x, w.lc), ("rep", w.xr, w.cases_tokens(w.case_rows.cases_rep)),
                             ("nc", w.xr, w.cases_tokens(w.case_rows.cases_nc))]:
            lm, lp, ex = forward(model, xx, lc, w.moy, w.st, w.lo, panel.device)
            out[name] = (lm.cpu().numpy(), torch.sigmoid(lp).cpu().numpy(), ex.cpu().numpy())
        rows.append(pd.DataFrame({"unique_id": panel.ids, "year": int(panel.year[w.k]), "week": int(panel.week[w.k]),
                                  "cases": w.y.cpu().numpy().astype(int),
                                  **{f"{v}_{n}": arr for n, (e, p, ex) in out.items() for v, arr in [("eta", e), ("p0", p), ("expected", ex)]}}))
        f_, r_, n_ = (out[k_][2].sum() for k_ in ["final", "rep", "nc"])
        print(f"  {yr}-W{int(panel.week[w.k]):02d}: predicted cases  final {f_:7.0f}   as entered {r_:7.0f}   with nowcast {n_:7.0f}", flush=True)
    pr = pd.concat(rows, ignore_index=True)
    ho = pd.read_csv(run / f"holdout_{yr}/All_predictions.csv.gz", dtype={"unique_id": str})
    chk = pr.merge(ho[["unique_id", "year", "week", "eta"]], on=["unique_id", "year", "week"])
    dif = np.abs(chk.eta_final - chk.eta)
    print(f"Check vs hold-out predictions: {len(chk):,} rows, |eta difference| median {np.median(dif):.4f}, "
          f"99th percentile {np.quantile(dif, .99):.4f}, correlation {np.corrcoef(chk.eta_final, chk.eta)[0, 1]:.5f}")
    od = run / f"realtime_{yr}"; od.mkdir(exist_ok=True)
    pr.to_csv(od / "All_predictions.csv.gz", index=False, float_format="%.6g")
    print(f"Wrote {od / 'All_predictions.csv.gz'}")


if __name__ == "__main__":
    main()
