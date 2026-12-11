"""The transformer's "why this locality" breakdown redone on the inputs as known on the plan day, for Foco's panel.

    python app/assistant/explain_realtime_dl.py            --run results/dl/train2023_mining_nb10
    python app/assistant/explain_realtime_dl.py --weekly   --run results/weekly/dl/train2023_mining_nb10_4wk

dl/explain_holdout.py (dl/weekly/explain_weekly.py) explains the hold-out predictions, made with the final inputs:
each input group in turn is set to a typical locality's value and the model re-run. Here the same is done for the
real-time predictions of dl/neighbours/predict_realtime_nb.py: own cases and cases nearby as entered plus the
nowcast, deforestation and mining alerts published by then, last year's maps. The typical locality is the mean of
those real-time inputs. Both scripts are imported unchanged; nothing they write is touched.
Writes app/data[/weekly]/realtime_parts_dl_mining.js (private: the case groups reflect case counts):
  {label, groups: [[key, label], ...], v: {key: [locality (page order) x periods + period - 1]}}, "total" included.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
SEC = Path.home() / "pixelMalariaBrazil_secrets"
sys.path.insert(0, str(ROOT / "dl" / "neighbours"))
sys.path.insert(0, str(ROOT / "dl"))
import predict_realtime_nb as R  # noqa: E402
from explain_holdout import log_expected  # noqa: E402
from predict_realtime import app_ids  # noqa: E402

NB_GROUP = ("Cases nearby (within 10 km)", ["nb10_log_lag1", "nb10_change"], None, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weekly", action="store_true")
    ap.add_argument("--run", required=True)
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--panel", default=None, help="the run's panel file, if not at the path saved with the run")
    ap.add_argument("--npz", default=None, help="save the effects in the panel's order to this file and stop (cluster runs, "
                                               "where the page files aren't); turn it into the page file with --from-npz")
    ap.add_argument("--from-npz", default=None, help="make the page file from a --npz file (no model run)")
    a = ap.parse_args()
    if a.from_npz:
        return write_page(np.load(a.from_npz, allow_pickle=True), a.weekly)
    run, yr = Path(a.run), a.year
    if a.weekly:
        sys.path.insert(0, str(ROOT / "dl/weekly"))
        import predict_realtime_weekly as B
        import explain_weekly as E
        model, panel, args = B.load(run, a.panel)
        I = B.Inputs(panel, SEC / "realtime_weekly", yr)
        targets, P = I.TS, 52
        nbf = SEC / f"realtime_weekly/neighbour_features_realtime_{yr}_4wk.npz"
        groups = dict(E.GROUPS)
        label = "Transformer + mining + neighbours, weekly (fit to 2023)"
    else:
        import predict_realtime as B
        import explain_holdout as E
        model, panel, args = B.load_run(run, a.panel, "auto")
        ti, yr = B.read_inputs(SEC / f"realtime/transformer_inputs_{yr}.csv.gz", panel)
        mr = pd.read_csv(SEC / f"realtime/mining_realtime_{yr}.csv.gz", dtype={"unique_id": str})
        li_of = {u: i for i, u in enumerate(panel.ids)}
        mr = mr[mr.unique_id.isin(li_of)].copy(); mr["li"] = mr.unique_id.map(li_of)
        targets, P = sorted(ti.t.unique()), 12
        nbf = SEC / f"realtime/neighbour_features_realtime_{yr}.npz"
        groups = dict(E.GROUPS)
        if "mine_alerta_w10" in panel.meta["features"]:
            groups["mining"] = E.MINING_GROUP
        label = "Transformer + mining + neighbours (fit to 2023)"
    groups["neighbours"] = NB_GROUP
    model.float()
    dev, W, feats = panel.device, args["window"], panel.meta["features"]
    NBI = R.nb_inputs(nbf, panel, W, dev)
    loc = torch.arange(panel.n_loc, device=dev)
    mean_emb = {"state": model.state(panel.state[loc]).mean(0).detach(), "loc": model.loc(loc).mean(0).detach()}
    eff = {g: np.full((panel.n_loc, P), np.nan, np.float32) for g in list(groups) + ["total"]}
    base_all = np.full((panel.n_loc, P), np.nan, np.float32)
    keep = [feats.index(c) for c in ["any_missing", "ONI_lag1", "alerta_known"] if c in feats]
    for t in targets:
        if a.weekly:
            m = B.Week(panel, I, t, W); k = int(panel.week[m.k]) - 1
        else:
            m = B.Month(panel, ti, t, W, mr); k = int(t - yr * 12) - 1
        x = R.set_nb(m.xr, panel, NBI[int(t)]["nc"], dev).float()          # inputs as known on the plan day
        lc = m.cases_tokens(m.case_rows.cases_nc)
        base = log_expected(model, x, lc, m.moy, m.st, m.lo, {}); base_all[:, k] = base
        xm, lcm = x.mean(0, keepdim=True).expand_as(x), lc.mean(0, keepdim=True).expand_as(lc)
        for g, (_, covs, cases, emb) in groups.items():
            x2, lc2 = x, lc
            if covs:
                x2 = x.clone(); ix = [feats.index(c) for c in covs if c in feats]; x2[..., ix] = xm[..., ix]
            if cases:
                lc2 = lc.clone(); pos = [W - 1] if cases == "last" else list(range(W - 1))
                lc2[:, pos] = lcm[:, pos]
            eff[g][:, k] = base - log_expected(model, x2, lc2, m.moy, m.st, m.lo, {emb: mean_emb[emb]} if emb else {})
        allx = xm.clone(); allx[..., keep] = x[..., keep]
        eff["total"][:, k] = base - log_expected(model, allx, lcm, m.moy, m.st, m.lo, mean_emb)
        top = sorted(groups, key=lambda g: -np.abs(eff[g][:, k]).mean())[:3]
        print(f"  {'week' if a.weekly else 'month'} {k + 1}: largest effects on average: " +
              ", ".join(f"{groups[g][0]} {np.abs(eff[g][:, k]).mean():.2f}" for g in top), flush=True)

    # check: the base predictions are dl/neighbours/predict_realtime_nb.py's "with nowcast" ones
    rp = run / f"realtime_{yr}/All_predictions.csv.gz"
    if rp.exists():
        per = "week" if a.weekly else "month"
        pr = pd.read_csv(rp, dtype={"unique_id": str}, usecols=["unique_id", per, "expected_nc"])
        li = pd.Series({u: i for i, u in enumerate(panel.ids)}); pr = pr[pr.unique_id.isin(li.index)]
        mine = base_all[li[pr.unique_id].to_numpy(), pr[per].to_numpy() - 1]
        d = np.abs(mine - np.log(pr.expected_nc.to_numpy()))
        print(f"Check vs {rp.name}: |log expected difference| median {np.nanmedian(d):.4f}, 99th pct {np.nanquantile(d, .99):.4f}")
    groups_l = [[g, groups[g][0]] for g in groups]
    z = dict(ids=np.array(panel.ids), label=label, year=yr, groups=json.dumps(groups_l), P=P,
             **{f"eff_{g}": eff[g] for g in eff})
    if a.npz:
        np.savez_compressed(a.npz, **z); print(f"Wrote {a.npz}"); return
    write_page(z, a.weekly)


def write_page(z, weekly):
    """The page file, in the page's locality order (needs app/data/app_data.js and the locality code mapping)."""
    ids, P, label, yr = list(z["ids"]), int(z["P"]), str(z["label"]), int(z["year"])
    groups_l = json.loads(str(z["groups"]))
    eff = {g: z[f"eff_{g}"] for g, _ in groups_l + [["total", ""]]}
    a = argparse.Namespace(weekly=weekly)
    panel_ids = ids
    ids = app_ids(ROOT / "app/data/app_data.js")
    li_of = {u: i for i, u in enumerate(panel_ids)}
    pi = np.array([li_of.get(u, -1) for u in ids])
    def page(arr):
        out = np.full((len(ids), P), np.nan, np.float32); ok = pi >= 0; out[ok] = arr[pi[ok]]
        return [None if not np.isfinite(v) else round(float(v), 3) for v in out.ravel()]
    o = {"label": label, "year": yr, "groups": groups_l, "v": {g: page(eff[g]) for g in eff}}
    od = ROOT / "app/data" / ("weekly" if a.weekly else ""); od.mkdir(exist_ok=True)
    fo = od / "realtime_parts_dl_mining.js"
    fo.write_text("window.REALTIME_PARTS_DL = " + json.dumps(o, separators=(",", ":")) + ";\n")
    print(f"Wrote {fo} ({fo.stat().st_size / 1e6:.1f} MB) for '{label}'")


if __name__ == "__main__":
    main()
