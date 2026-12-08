"""Which inputs drive the weekly transformer's predictions in the hold-out year (weekly copy of dl/explain_holdout.py).

    python dl/weekly/explain_weekly.py --run results/weekly/dl/train2023_mining [--panel PANEL.npz]

Same method as the monthly: each group of inputs is in turn set to what a typical locality had that week (the mean
over localities, at every one of the 104 weeks the model reads; for the state and locality embeddings, the mean
embedding), everything else left as it was, and the model re-run. The change in log expected cases is that group's
effect. Effects don't add up to the total (the inputs interact); the total is the prediction against one with every
group typical.

Writes (no case counts):
  <run>/explain_weekly.json   groups, per-group and per-input summaries over locality-weeks (all, and each week's
                              top 5% by expected cases), as app/data/explain_dl_mining.js; "weekly_mean_abs" in place
                              of "monthly_mean_abs".
  <run>/explain_weekly_effects.npz   per locality-week, each group's effect and the total (float16), with ids and weeks
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from train_weekly import WeeklyForecaster, WeeklyPanel   # noqa: E402
import train as T                                     # noqa: E402
from model import hurdle_mean                         # noqa: E402

GROUPS = {
    "cases_last":  ("Cases last week", [], "last", None),
    "cases_early": ("Cases in the weeks before", [], "earlier", None),
    "forest":      ("Deforestation and forest cover", ["primary_prop_lag1", "secondary_prop_lag1",
                    "deforestation_change_52wk_period_primary", "forest_area_prop", "edge_change_lag1"], None, None),
    "population":  ("Population", ["population"], None, None),
    "access":      ("Roads and protected areas", ["protected_prop", "unpaved_km", "paved_km"], None, None),
    "temp":        ("Temperature", ["temp_c_weekly_max_lag2"], None, None),
    "precip":      ("Rainfall", ["precip_mm_weekly_total_lag2"], None, None),
    "state":       ("State", [], None, "state"),
    "loc":         ("Locality effect (learned)", [], None, "loc"),
    "mining":      ("Mining nearby", [f"mine_{s}_w{k}" for s in ("map", "alerta") for k in (2, 5, 10, 25)], None, None),
}
VARS = [
    ("cases_last", "Cases, last week", "Case history", "log(1 + cases), week before the target"),
    ("cases_early", "Cases, the 103 weeks before that", "Case history", "log(1 + cases), one token per week"),
    ("primary_prop_lag1", "Primary forest deforestation, last month", "Deforestation and forest cover", "share of the 2 km buffer, standardized"),
    ("secondary_prop_lag1", "Secondary forest deforestation, last month", "Deforestation and forest cover", "share of the buffer, standardized"),
    ("deforestation_change_52wk_period_primary", "52-week change in primary deforestation", "Deforestation and forest cover", "standardized"),
    ("forest_area_prop", "Forest area", "Deforestation and forest cover", "share of the buffer, standardized"),
    ("edge_change_lag1", "Forest edge change", "Deforestation and forest cover", "standardized"),
    ("population", "Population", "Population", "log(1 + people), standardized"),
    ("protected_prop", "Protected area", "Roads and protected areas", "share of the buffer, standardized"),
    ("unpaved_km", "Unpaved roads", "Roads and protected areas", "log(1 + km), standardized"),
    ("paved_km", "Paved roads", "Roads and protected areas", "log(1 + km), standardized"),
    ("temp_c_weekly_max_lag2", "Temperature, weekly maximum (2 weeks before)", "Temperature", "°C, standardized (ERA5-Land)"),
    ("precip_mm_weekly_total_lag2", "Rainfall, weekly total (2 weeks before)", "Rainfall", "mm, standardized (ERA5-Land)"),
    ("any_missing", "Missing-data flag", "Data quality", "1 if any covariate was filled in"),
    *[(f"mine_map_w{k}", f"Garimpo nearby, half weight at {k} km", "Mining nearby",
       "log(1 + distance-weighted ha), previous year's map, standardized") for k in (2, 5, 10, 25)],
    *[(f"mine_alerta_w{k}", f"New illegal-mining clearings, half weight at {k} km", "Mining nearby",
       "log(1 + distance-weighted ha), past 52 weeks (Alerta), standardized") for k in (2, 5, 10, 25)],
    ("alerta_known", "Alerta available", "Data quality", "1 from 2020, when the 52-week Alerta window is complete"),
    ("state", "State", "State", "learned embedding"),
    ("loc", "Locality effect", "Locality effect (learned)", "learned embedding, one per locality"),
    ("ONI_lag1", "El Niño (ONI)", "Same for every locality", "not tested: identical across localities"),
    ("moy", "Week of year", "Same for every locality", "not tested: identical across localities"),
]


@torch.no_grad()
def log_expected(model, x, lc, moy, st, lo, emb_mean, dev, bs=4096):
    hooks = [getattr(model, n).register_forward_hook(lambda m, i, o, v=v: v.expand_as(o)) for n, v in emb_mean.items()]
    out = []
    try:
        for i in range(0, x.shape[0], bs):
            s = slice(i, i + bs)
            with T.autocast(dev):
                lm, lp = model(x[s], lc[s], moy[s], st[s], lo[s])
            out.append(torch.log(hurdle_mean(lm.float(), lp.float(), model.log_size.detach().float())))
    finally:
        for h in hooks:
            h.remove()
    return torch.cat(out).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/weekly/dl/train2023_mining")
    ap.add_argument("--panel", default=None)
    ap.add_argument("--year", type=int, default=2024)
    a = ap.parse_args()
    run = Path(a.run)
    ck = torch.load(run / "model.pt", map_location="cpu", weights_only=False)
    args = ck["args"]
    dev = T.pick_device("auto")
    panel = WeeklyPanel(Path(a.panel or args["panel"]).expanduser(), args["window"], dev)
    model = WeeklyForecaster(panel.n_feat, panel.n_loc, int(panel.state.max()) + 1, window=args["window"], d=args["d"],
                             heads=args["heads"], layers=args["layers"], loc_dim=args["loc_dim"], dropout=args["dropout"])
    model.load_state_dict(ck["state_dict"]); model.to(dev).eval()
    W, feats = args["window"], panel.meta["features"]
    loc = torch.arange(panel.n_loc, device=dev)
    ts = np.flatnonzero(panel.year == a.year)
    nw = len(ts)
    mean_emb = {"state": model.state(panel.state[loc]).mean(0), "loc": model.loc(loc).mean(0)}
    eff = {g: np.full((panel.n_loc, nw), np.nan, np.float32) for g in list(GROUPS) + ["total"]}
    base_all = np.full((panel.n_loc, nw), np.nan, np.float32)
    effv = {v: np.full((panel.n_loc, nw), np.nan, np.float32) for v, *_ in VARS if v in feats and v != "ONI_lag1"}
    for k, t in enumerate(ts):
        (x, lc, moy, st, lo), _ = panel.batch(loc, torch.full_like(loc, int(t)))
        x = x.float()
        le = lambda x_, lc_, emb={}: log_expected(model, x_, lc_, moy, st, lo, emb, dev)   # noqa: E731
        base = le(x, lc); base_all[:, k] = base
        xm, lcm = x.mean(0, keepdim=True).expand_as(x), lc.mean(0, keepdim=True).expand_as(lc)
        for g, (_, covs, cases, emb) in GROUPS.items():
            x2, lc2 = x, lc
            if covs:
                x2 = x.clone(); ix = [feats.index(c) for c in covs]; x2[..., ix] = xm[..., ix]
            if cases:
                lc2 = lc.clone(); pos = [W - 1] if cases == "last" else list(range(W - 1)); lc2[:, pos] = lcm[:, pos]
            eff[g][:, k] = base - le(x2, lc2, {emb: mean_emb[emb]} if emb else {})
        for v in effv:
            x2 = x.clone(); fi = feats.index(v); x2[..., fi] = xm[..., fi]
            effv[v][:, k] = base - le(x2, lc)
        allx = xm.clone(); keep = [feats.index(c) for c in ["any_missing", "ONI_lag1", "alerta_known"] if c in feats]
        allx[..., keep] = x[..., keep]
        eff["total"][:, k] = base - le(allx, lcm, mean_emb)
        print(f"  {a.year}-W{k + 1:02d}: " + ", ".join(f"{GROUPS[g][0]} {np.abs(eff[g][:, k]).mean():.2f}"
              for g in sorted(GROUPS, key=lambda g: -np.abs(eff[g][:, k]).mean())[:3]), flush=True)

    top = base_all >= np.quantile(base_all, 0.95, axis=0, keepdims=True)
    allm = np.isfinite(base_all)

    def summ(d, mask):
        v = d[mask]
        return {"q": np.round(np.exp(np.quantile(v, [.05, .25, .5, .75, .95])), 4).tolist(),
                "mean_abs": round(float(np.exp(np.abs(v).mean())), 4),
                "weekly_mean_abs": [round(float(np.exp(np.abs(d[mask[:, k], k]).mean())), 4) for k in range(nw)]}
    summary = {sub: {g: summ(eff[g], m) for g in list(GROUPS) + ["total"]} for sub, m in [("all", allm), ("top5", top & allm)]}
    vsum = {sub: {v: summ(effv[v], m) for v in effv} for sub, m in [("all", allm), ("top5", top & allm)]}
    for sub in vsum:
        for v in ("cases_last", "cases_early", "state", "loc"):
            vsum[sub][v] = summary[sub][v]
    variables = [{"name": v, "label": lab, "group": grp, "how": how, "tested": v in vsum["all"],
                  **({"all": vsum["all"][v], "top5": vsum["top5"][v]} if v in vsum["all"] else {})}
                 for v, lab, grp, how in VARS if v in feats or v in ("cases_last", "cases_early", "state", "loc", "moy")]
    out = {"year": a.year, "window": W, "groups": [[g, GROUPS[g][0]] for g in GROUPS], "summary": summary,
           "variables": variables, "n": {"all": int(allm.sum()), "top5": int((top & allm).sum())}}
    (run / "explain_weekly.json").write_text(json.dumps(out))
    # per locality-week effects, for the page's "why this locality" panel (app/weekly/prepare_weekly_page.py)
    np.savez_compressed(run / "explain_weekly_effects.npz", ids=np.asarray(panel.ids), weeks=panel.week[ts],
                        **{g: eff[g].astype(np.float16) for g in eff})
    print(f"Wrote {run / 'explain_weekly.json'}")


if __name__ == "__main__":
    main()
