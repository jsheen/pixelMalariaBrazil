"""Transformer predictions for each month of the hold-out year redone with only what was known on the 10th.

    python dl/predict_realtime.py --run results/dl/train2023 \
        --inputs ~/pixelMalariaBrazil_secrets/realtime/transformer_inputs_2024.csv.gz

The trained model (RUN/model.pt) is kept; its inputs are replaced, token by token, by the ones
app/prepare_realtime_data.R builds (see the note there): last 12 months' cases as entered by the 10th, either
as they stand ("rep") or with the nowcast ("nc"), and year-yr covariates from the maps and alerts out by then.
Each target month is predicted three ways: final inputs (as in the hold-out), rep and nc.

A run with the mining inputs (dl/prepare.py --mining) also gets its Alerta illegal-mining inputs as known on the 10th
(--mining-inputs, from pipeline/mining_features.py), for every token t-24 .. t; the garimpo map is the previous
year's, as in the hold-out, and is kept. Its page file is app/data/realtime_dl_mining.js (window.REALTIME_DL_MINING).

Writes
  app/data/realtime_dl.js                       for the page: per locality-month, the change in log(mu) from
                                                the final-input prediction (dnc, draw) and p0 under each (no counts)
  RUN/realtime_<year>/All_predictions.csv.gz    expected and p0 under final / rep / nc   <- keep local
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import Forecaster, hurdle_mean  # noqa: E402
from train import Panel, pick_device  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
COVS = ["forest_area_prop", "population", "edge_change_lag1", "primary_prop_lag1", "secondary_prop_lag1",
        "deforestation_change_12mo_period_primary"]


def app_ids(path):
    """Locality ids in the page's order: the page lists codes; the mapping (app/prepare_app_data.R) gives the ids."""
    s = Path(path).read_text()
    codes = json.loads(s[s.index("{"): s.rindex("}") + 1])["locs"]["id"]
    cm = pd.read_csv(Path(os.environ.get("LOCALITY_CODES", "~/pixelMalariaBrazil_secrets/app_locality_codes.csv")).expanduser(),
                     dtype={"unique_id": str}).sort_values("index")
    if cm.code.tolist() != codes:
        raise SystemExit("Locality codes don't match app_data.js: rerun app/prepare_app_data.R")
    return cm.unique_id.tolist()


def load_run(run, panel_path=None, device="auto"):
    """The trained model and its panel."""
    run = Path(run)
    ck = torch.load(run / "model.pt", map_location="cpu", weights_only=False)
    args = ck["args"]
    device = pick_device(device)
    pp = Path(panel_path or args["panel"]).expanduser()
    if not pp.exists():                                         # trained on the cluster: same file name, local secrets
        pp = Path("~/pixelMalariaBrazil_secrets/dl").expanduser() / pp.name
    panel = Panel(pp, args["window"], device)
    model = Forecaster(panel.n_feat, panel.n_loc, int(panel.state.max()) + 1, window=args["window"], d=args["d"],
                       heads=args["heads"], layers=args["layers"], loc_dim=args["loc_dim"], dropout=args["dropout"])
    model.load_state_dict(ck["state_dict"]); model.to(device).eval()
    return model, panel, args


def read_inputs(path, panel):
    ti = pd.read_csv(Path(path).expanduser(), dtype={"unique_id": str})
    li_of = {u: i for i, u in enumerate(panel.ids)}
    ti = ti[ti.unique_id.isin(li_of)].copy()
    ti["li"] = ti.unique_id.map(li_of)
    return ti, int(ti.t.min() - 1) // 12


class Month:
    """One target month t for every locality: final inputs (x, lc) and real-time covariates (xr); cases_tokens(v)
    puts counts v (aligned with self.case_rows) into the last 12 months' case tokens."""

    def __init__(self, panel, ti, t, window, mr=None):
        dev = panel.device
        t0 = int(panel.year[0]) * 12 + int(panel.month[0])
        loc = torch.arange(panel.n_loc, device=dev)
        (self.x, self.lc, self.moy, self.st, self.lo), self.y = panel.batch(loc, torch.full_like(loc, t - t0))
        sub = ti[ti.t == t]
        L = torch.from_numpy(sub.li.to_numpy().copy()).to(dev)
        P = torch.from_numpy((sub.u - t + window).to_numpy().copy()).to(dev)   # token position (target = window)
        self.xr = self.x.clone()
        feats, scale = panel.meta["features"], panel.meta["scale"]
        for f in COVS:                                           # year-yr covariates as known by then
            v = sub[f].to_numpy(dtype=float)
            ok = ~np.isnan(v)
            if ok.any():
                sc = scale[f]
                z = np.log1p(np.clip(v[ok], 0, None)) if sc["log1p"] else v[ok]
                self.xr[L[ok], P[ok], feats.index(f)] = torch.from_numpy(((z - sc["mean"]) / sc["sd"]).astype(np.float32)).to(dev)
        if mr is not None:                                       # Alerta mining as known by then, tokens t-24 .. t
            ms = mr[(mr.t == t) & (mr.u >= t - window)]
            Lm = torch.from_numpy(ms.li.to_numpy().copy()).to(dev)
            Pm = torch.from_numpy((ms.u - t + window).to_numpy().copy()).to(dev)
            for f in [c for c in ms.columns if c.startswith("mine_alerta_")]:
                sc = scale[f]
                v = ms[f].to_numpy(dtype=float)
                self.xr[Lm, Pm, feats.index(f)] = torch.from_numpy(((v - sc["mean"]) / sc["sd"]).astype(np.float32)).to(dev)
        ok = ~np.isnan(sub.cases_rep.to_numpy(dtype=float))
        self.case_rows = sub[ok]
        self._L, self._P = L[torch.from_numpy(ok).to(dev)], P[torch.from_numpy(ok).to(dev)]
        self.device = dev

    def cases_tokens(self, v):
        lc = self.lc.clone()
        lc[self._L, self._P] = torch.from_numpy(np.log1p(np.asarray(v, dtype=np.float32))).to(self.device)
        return lc


@torch.no_grad()
def forward(model, m, x, lc, bs=8192):
    lm, lp = [], []
    for i in range(0, x.shape[0], bs):
        s = slice(i, i + bs)
        a_, b_ = model(x[s], lc[s], m.moy[s], m.st[s], m.lo[s])
        lm.append(a_.float()); lp.append(b_.float())
    lm, lp = torch.cat(lm), torch.cat(lp)
    return lm, lp, hurdle_mean(lm, lp, model.log_size.detach().float())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=ROOT / "results/dl/train2023")
    ap.add_argument("--panel", default=None, help="default: the panel the run was trained on")
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--label", default=None, help="the run's label on the page (default: the app's transformer run)")
    ap.add_argument("--mining-inputs", default="~/pixelMalariaBrazil_secrets/realtime/mining_realtime_2024.csv.gz",
                    help="Alerta mining inputs as known on the 10th (used only if the run has the mining inputs)")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    run = Path(a.run)
    model, panel, args = load_run(run, a.panel, a.device)
    ti, yr = read_inputs(a.inputs, panel)
    mining = "mine_alerta_w10" in panel.meta["features"]
    mr = None
    if mining:
        mr = pd.read_csv(Path(a.mining_inputs).expanduser(), dtype={"unique_id": str})
        li_of = {u: i for i, u in enumerate(panel.ids)}
        mr = mr[mr.unique_id.isin(li_of)].copy(); mr["li"] = mr.unique_id.map(li_of)
        print(f"Mining run: Alerta mining inputs as known on the 10th from {a.mining_inputs} ({len(mr):,} rows)")
    print(f"{panel.n_loc} localities in the panel; inputs for {ti.unique_id.nunique()} localities, "
          f"{ti.t.nunique()} target months of {yr}, {len(ti):,} rows; device {panel.device}")
    rows = []
    for t in sorted(ti.t.unique()):
        m = Month(panel, ti, t, args["window"], mr)
        out = {}
        for name, xx, lc in [("final", m.x, m.lc), ("rep", m.xr, m.cases_tokens(m.case_rows.cases_rep)),
                             ("nc", m.xr, m.cases_tokens(m.case_rows.cases_nc))]:
            lm, lp, ex = forward(model, m, xx, lc)
            out[name] = (lm.cpu().numpy(), torch.sigmoid(lp).cpu().numpy(), ex.cpu().numpy())
        rows.append(pd.DataFrame({"unique_id": panel.ids, "year": yr, "month": t - yr * 12, "cases": m.y.cpu().numpy().astype(int),
                                  **{f"{k}_{n}": v for n, (e, p, x_) in out.items() for k, v in [("eta", e), ("p0", p), ("expected", x_)]}}))
        f, r, n = (out[k][2].sum() for k in ["final", "rep", "nc"])
        print(f"  {yr}-{t - yr * 12:02d}: predicted cases  final inputs {f:8.0f}   as entered {r:8.0f}   with nowcast {n:8.0f}")
    pr = pd.concat(rows, ignore_index=True)

    # check: final inputs reproduce the hold-out predictions (those were made on GPU in bf16)
    ho = pd.read_csv(run / f"holdout_{yr}/All_predictions.csv.gz", dtype={"unique_id": str})
    chk = pr.merge(ho[["unique_id", "year", "month", "eta"]], on=["unique_id", "year", "month"])
    dif = np.abs(chk.eta_final - chk.eta)
    print(f"Check vs hold-out predictions: {len(chk):,} rows, |eta difference| median {np.median(dif):.4f}, "
          f"99th percentile {np.quantile(dif, .99):.4f}, correlation {np.corrcoef(chk.eta_final, chk.eta)[0, 1]:.5f}")
    od = run / f"realtime_{yr}"
    od.mkdir(exist_ok=True)
    pr.to_csv(od / "All_predictions.csv.gz", index=False, float_format="%.6g")
    print(f"Wrote {od / 'All_predictions.csv.gz'}")

    # page file, in the app's locality order: index j = locality * 12 + month - 1
    ids = app_ids(ROOT / "app/data/app_data.js")
    N = len(ids)
    j = pd.Series(range(N), index=ids).reindex(pr.unique_id).to_numpy()
    keep = ~np.isnan(j)
    jj = (j[keep].astype(int) * 12 + pr.month.to_numpy()[keep] - 1)

    def arr(v, dig):
        a_ = np.full(N * 12, np.nan); a_[jj] = np.round(v[keep], dig)
        return [None if np.isnan(z) else float(z) for z in a_]

    label = a.label
    if label is None:
        s = (ROOT / "app/data/app_data.js").read_text()
        labs = [m["label"] for m in json.loads(s[s.index("{"): s.rindex("}") + 1])["models"]]
        label = next((l for l in labs if "transformer" in l.lower() and ("mining" in l.lower()) == mining), None)
        if label is None:
            raise SystemExit("No transformer run on the page: pass --label")
    res = {"label": label, "year": yr, "created": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
           "dnc": arr(pr.eta_nc.to_numpy() - pr.eta_final.to_numpy(), 4),
           "draw": arr(pr.eta_rep.to_numpy() - pr.eta_final.to_numpy(), 4),
           "p0nc": arr(pr.p0_nc.to_numpy(), 4), "p0raw": arr(pr.p0_rep.to_numpy(), 4)}
    fo = ROOT / f"app/data/realtime_dl{'_mining' if mining else ''}.js"
    fo.write_text(f"window.REALTIME_DL{'_MINING' if mining else ''} = " + json.dumps(res, separators=(",", ":")) + ";\n")
    print(f"Wrote {fo} ({fo.stat().st_size / 1e6:.1f} MB) for '{label}', {keep.sum():,} locality-months")


if __name__ == "__main__":
    main()
