"""Which inputs drive the transformer's prediction for each locality and month of the hold-out year.

    python dl/explain_holdout.py [--run results/dl/train2023]

The transformer is not a sum of terms, so its prediction can't be split the way INLA's can. Instead, each group
of inputs is in turn set to what a typical locality had that month (the mean over localities, at every one of the
24 months the model reads; for the state and locality embeddings, the mean embedding), with everything else left
as it was, and the model is re-run. The change in log expected cases is that group's effect: how much the
prediction would move if this locality looked typical on that one input. Effects don't add up to the total
(the inputs interact); the total is the prediction against one with every group typical.

Writes, for the page's "why this locality" panel (no case counts):
  app/data/contrib/dl_<municipality>.js   per locality-month: the effect of each group and the total
  app/data/explain_dl.js                  the groups, the run's label and the year
A run with the mining inputs (dl/prepare.py --mining) gets a "Mining nearby" group and writes contrib/dlm_*.js and
app/data/explain_dl_mining.js (window.EXPLAIN_DL_MINING) instead, so both runs can be on the page.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import hurdle_mean  # noqa: E402
from predict_realtime import app_ids, load_run  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

# group -> (label, covariates, case positions: "last" | "earlier" | None, embedding: "state" | "loc" | None)
GROUPS = {
    "cases_last":  ("Cases last month", [], "last", None),
    "cases_early": ("Cases in the months before", [], "earlier", None),
    "forest":      ("Deforestation and forest cover", ["primary_prop_lag1", "secondary_prop_lag1",
                    "deforestation_change_12mo_period_primary", "forest_area_prop", "edge_change_lag1"], None, None),
    "population":  ("Population", ["population"], None, None),
    "access":      ("Roads and protected areas", ["protected_prop", "unpaved_km", "paved_km"], None, None),
    "temp":        ("Temperature", ["temp_c_monthly_max_lag1"], None, None),
    "precip":      ("Rainfall", ["precip_mm_monthly_total_lag1"], None, None),
    "state":       ("State", [], None, "state"),
    "loc":         ("Locality effect (learned)", [], None, "loc"),
}
MINE = [f"mine_{s}_w{k}" for s in ("map", "alerta") for k in (2, 5, 10, 25)]
MINING_GROUP = ("Mining nearby", MINE, None, None)


# every input the model reads, for the Effects tab's table: (name, label, group, how it enters)
VARS = [
    ("cases_last", "Cases, last month", "Case history", "log(1 + cases), month before the target"),
    ("cases_early", "Cases, the 23 months before that", "Case history", "log(1 + cases), one token per month"),
    ("primary_prop_lag1", "Primary forest deforestation, last month", "Deforestation and forest cover", "share of the 2 km buffer, standardized"),
    ("secondary_prop_lag1", "Secondary forest deforestation, last month", "Deforestation and forest cover", "share of the buffer, standardized"),
    ("deforestation_change_12mo_period_primary", "12-month change in primary deforestation", "Deforestation and forest cover", "standardized"),
    ("forest_area_prop", "Forest area", "Deforestation and forest cover", "share of the buffer, standardized"),
    ("edge_change_lag1", "Forest edge change, last month", "Deforestation and forest cover", "standardized"),
    ("population", "Population", "Population", "log(1 + people), standardized"),
    ("protected_prop", "Protected area", "Roads and protected areas", "share of the buffer, standardized"),
    ("unpaved_km", "Unpaved roads", "Roads and protected areas", "log(1 + km), standardized"),
    ("paved_km", "Paved roads", "Roads and protected areas", "log(1 + km), standardized"),
    ("temp_c_monthly_max_lag1", "Temperature, monthly maximum", "Temperature", "°C, standardized (ERA5-Land)"),
    ("precip_mm_monthly_total_lag1", "Rainfall, monthly total", "Rainfall", "mm, standardized (ERA5-Land)"),
    ("any_missing", "Missing-data flag", "Data quality", "1 if any covariate was filled in"),
    *[(f"mine_map_w{k}", f"Garimpo nearby, half weight at {k} km", "Mining nearby",
       "log(1 + distance-weighted ha), previous year's map, standardized") for k in (2, 5, 10, 25)],
    *[(f"mine_alerta_w{k}", f"New illegal-mining clearings, half weight at {k} km", "Mining nearby",
       "log(1 + distance-weighted ha), past 12 months (Alerta), standardized") for k in (2, 5, 10, 25)],
    ("alerta_known", "Alerta available", "Data quality", "1 from 2020, when the 12-month Alerta window is complete"),
    ("state", "State", "State", "learned embedding"),
    ("loc", "Locality effect", "Locality effect (learned)", "learned embedding, one per locality"),
    ("ONI_lag1", "El Niño (ONI)", "Same for every locality", "not tested: identical across localities"),
    ("moy", "Month of year", "Same for every locality", "not tested: identical across localities"),
]


@torch.no_grad()
def log_expected(model, x, lc, moy, st, lo, emb_mean, bs=8192):
    """log expected cases; emb_mean {"state"/"loc": mean vector} replaces that embedding's output."""
    hooks = []
    for name, v in emb_mean.items():
        mod = getattr(model, name)
        hooks.append(mod.register_forward_hook(lambda m, i, o, v=v: v.expand_as(o)))
    out = []
    try:
        for i in range(0, x.shape[0], bs):
            s = slice(i, i + bs)
            lm, lp = model(x[s], lc[s], moy[s], st[s], lo[s])
            out.append(torch.log(hurdle_mean(lm.float(), lp.float(), model.log_size.detach().float())))
    finally:
        for h in hooks:
            h.remove()
    return torch.cat(out).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=ROOT / "results/dl/train2023")
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--label", default=None, help="the run's label on the page (default: its transformer run)")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    model, panel, args = load_run(a.run, None, a.device)
    W, dev = args["window"], panel.device
    feats = panel.meta["features"]
    mining = "mine_alerta_w10" in feats
    groups = {**GROUPS, "mining": MINING_GROUP} if mining else GROUPS
    key = "dlm" if mining else "dl"
    loc = torch.arange(panel.n_loc, device=dev)
    t0 = int(panel.year[0]) * 12 + int(panel.month[0])
    mean_emb = {"state": model.state(panel.state[loc]).mean(0), "loc": model.loc(loc).mean(0)}

    eff = {g: np.full((panel.n_loc, 12), np.nan, np.float32) for g in list(groups) + ["total"]}
    base_all = np.full((panel.n_loc, 12), np.nan, np.float32)
    single = [v for v, *_ in VARS if v in feats]                 # covariates tested one at a time (summary only)
    effv = {v: np.full((panel.n_loc, 12), np.nan, np.float32) for v in single if v != "ONI_lag1"}
    for mo in range(1, 13):
        (x, lc, moy, st, lo), _ = panel.batch(loc, torch.full_like(loc, a.year * 12 + mo - t0))
        base = log_expected(model, x, lc, moy, st, lo, {})
        base_all[:, mo - 1] = base
        xm, lcm = x.mean(0, keepdim=True).expand_as(x), lc.mean(0, keepdim=True).expand_as(lc)
        for g, (_, covs, cases, emb) in groups.items():
            x2, lc2 = x, lc
            if covs:
                x2 = x.clone(); ix = [feats.index(c) for c in covs]; x2[..., ix] = xm[..., ix]
            if cases:
                lc2 = lc.clone(); pos = [W - 1] if cases == "last" else list(range(W - 1))
                lc2[:, pos] = lcm[:, pos]
            alt = log_expected(model, x2, lc2, moy, st, lo, {emb: mean_emb[emb]} if emb else {})
            eff[g][:, mo - 1] = base - alt
        for v in effv:                                           # each covariate on its own
            x2 = x.clone(); fi = feats.index(v); x2[..., fi] = xm[..., fi]
            effv[v][:, mo - 1] = base - log_expected(model, x2, lc, moy, st, lo, {})
        allx = xm.clone()                        # every group typical (any_missing and ONI kept as they are)
        keep = [feats.index(c) for c in ["any_missing", "ONI_lag1", "alerta_known"] if c in feats]
        allx[..., keep] = x[..., keep]
        eff["total"][:, mo - 1] = base - log_expected(model, allx, lcm, moy, st, lo, mean_emb)
        top = sorted(groups, key=lambda g: -np.abs(eff[g][:, mo - 1]).mean())[:3]
        print(f"  {a.year}-{mo:02d}: largest effects on average: " +
              ", ".join(f"{groups[g][0]} {np.abs(eff[g][:, mo - 1]).mean():.2f}" for g in top), flush=True)

    # page files, in the page's locality order
    ids = app_ids(ROOT / "app/data/app_data.js")
    s = (ROOT / "app/data/app_data.js").read_text()
    ad = json.loads(s[s.index("{"): s.rindex("}") + 1])
    li_of = {u: i for i, u in enumerate(panel.ids)}
    mun = np.array(ad["locs"]["mun"])
    cdir = ROOT / "app/data/contrib"; cdir.mkdir(parents=True, exist_ok=True)
    for f in cdir.glob(f"{key}_*.js"):
        f.unlink()
    for m_ in np.unique(mun):
        page_i = [i for i in np.flatnonzero(mun == m_) if ids[i] in li_of]
        if not page_i:
            continue
        pi = np.array([li_of[ids[i]] for i in page_i])
        o = {"key": f"{key}_{m_}", "li": np.repeat(page_i, 12).tolist(), "month": np.tile(np.arange(1, 13), len(page_i)).tolist(),
             "v": {g: np.round(eff[g][pi].ravel(), 3).tolist() for g in eff}}
        (cdir / f"{key}_{m_}.js").write_text("window.CONTRIB_IN(" + json.dumps(o, separators=(",", ":")) + ");\n")
    label = a.label or next(m["label"] for m in ad["models"]
                            if "transformer" in m["label"].lower() and ("mining" in m["label"].lower()) == mining)
    # summaries for the Effects tab: per group, the effect as a factor on expected cases across locality-months,
    # for all localities and for each month's top 5% by expected cases (the ones a plan would visit)
    top = base_all >= np.quantile(base_all, 0.95, axis=0, keepdims=True)
    def summ(d, mask):
        v = d[mask]
        q = np.exp(np.quantile(v, [.05, .25, .5, .75, .95]))
        return {"q": np.round(q, 4).tolist(), "mean_abs": round(float(np.exp(np.abs(v).mean())), 4),
                "monthly_mean_abs": [round(float(np.exp(np.abs(d[mask[:, k], k]).mean())), 4) for k in range(12)]}
    allm = np.isfinite(base_all)
    summary = {sub: {g: summ(eff[g], mask) for g in list(groups) + ["total"]}
               for sub, mask in [("all", allm), ("top5", top & allm)]}
    vsum = {sub: {v: summ(effv[v], mask) for v in effv} for sub, mask in [("all", allm), ("top5", top & allm)]}
    for sub in vsum:                                             # case history, state and locality: from the groups
        for v in ("cases_last", "cases_early", "state", "loc"):
            vsum[sub][v] = summary[sub][v]
    variables = [{"name": v, "label": lab, "group": grp, "how": how, "tested": v in vsum["all"],
                  **({"all": vsum["all"][v], "top5": vsum["top5"][v]} if v in vsum["all"] else {})}
                 for v, lab, grp, how in VARS if v in feats or v in ("cases_last", "cases_early", "state", "loc", "moy")]
    meta = {"label": label, "year": a.year, "dir": "data/contrib", "key": key,
            "groups": [[g, groups[g][0]] for g in groups], "summary": summary, "variables": variables, "window": W,
            "n": {"all": int(allm.sum()), "top5": int((top & allm).sum())}}
    sfx = "_mining" if mining else ""
    (ROOT / f"app/data/explain_dl{sfx}.js").write_text(f"window.EXPLAIN_DL{sfx.upper()} = " + json.dumps(meta) + ";\n")
    print(f"Wrote {len(list(cdir.glob(f'{key}_*.js')))} municipality files and app/data/explain_dl{sfx}.js for '{label}'")


if __name__ == "__main__":
    main()
