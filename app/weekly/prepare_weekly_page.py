"""Data for app/weekly.html, in the formats app/index.html reads, by epi week (52 periods) instead of month.

    python app/weekly/prepare_weekly_page.py

Localities are the monthly page's (app/data/app_data.js: same codes, order and positions). Writes app/data/weekly/:
  app_data.js         window.APP_DATA: per: 52, weeks, locs, and the two weekly runs (INLA with case lags + mining,
                      transformer with mining): mu (NB mean), cases, last week's cases, the transformer's p0 per row;
                      INLA's IRRs (and the monthly fit's, for the Effects tab) and its per-term contributions
  contrib/mw_<mun>.js INLA per-term contributions (All_contributions.csv.gz from cluster/weekly/contrib_holdout_weekly.R)
  contrib/dlw_<mun>.js transformer input-group effects (explain_weekly_effects.npz from dl/weekly/explain_weekly.py)
  realtime.js         window.REALTIME: last week's cases as entered by the plan day and with the nowcast, the cases of each
                      planning window (sparse), entered shares by state (app/weekly/prepare_realtime_weekly.R)
  realtime_mining.js  window.REALTIME_MINING: INLA's change in log mu with / without the nowcast
  realtime_dl_mining.js window.REALTIME_DL_MINING: the transformer's (dl/weekly/predict_realtime_weekly.py), and its p0
  explain_dl_mining.js window.EXPLAIN_DL_MINING: the Effects tab's transformer summaries
  compare_mining.js   window.COMPARE_MINING: bootstrap comparisons, real time and hindsight (dl/weekly/bootstrap_weekly.py),
                      nowcast draws (dl/weekly/nowcast_draws_weekly.py), and the monthly page's hindsight shares
Arrays are indexed locality * 52 + week - 1. Mostly-zero arrays are written sparse ({"sparse": length, "j", "v",
"nulls"}) and expanded by the page. Holds case counts: local only (app/weekly/build_public_weekly.py makes the public copy).
"""
import datetime as dt
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline/weekly"))
from epiweek import week_start, weeks_in_year  # noqa: E402

YEAR = 2024
INLA_DIR = ROOT / "results/weekly/holdout_2km/train2023_fixrho"
DL_DIR = ROOT / "results/weekly/dl/train2023_mining"
RTW = Path("~/pixelMalariaBrazil_secrets/realtime_weekly").expanduser()
CODES = Path("~/pixelMalariaBrazil_secrets/app_locality_codes.csv").expanduser()
OUT = ROOT / "app/data/weekly"
LAB_I, LAB_D = "INLA case lags + mining, weekly (fit to 2023)", "Transformer + mining, weekly (fit to 2023)"
UF = {"11": "Rondônia", "12": "Acre", "13": "Amazonas", "14": "Roraima", "15": "Pará", "16": "Amapá", "17": "Tocantins",
      "21": "Maranhão", "51": "Mato Grosso"}


def load_js(path):
    s = Path(path).read_text()
    return json.loads(s[s.index("{"): s.rindex("}") + 1])


def write_js(name, var, obj):
    f = OUT / name
    f.write_text(f"window.{var} = " + json.dumps(obj, separators=(",", ":"), allow_nan=False) + ";\n")
    print(f"Wrote {f.relative_to(ROOT)} ({f.stat().st_size / 1e6:.1f} MB)")


def rnd(a, sig=None, dec=None):
    """Dense list with nulls for NaN, rounded to sig significant digits or dec decimals."""
    a = np.asarray(a, dtype=float); out = []
    for v in a:
        if not math.isfinite(v):
            out.append(None)
        elif dec is not None:
            r = round(v, dec); out.append(int(r) if r == int(r) else r)
        elif v == 0:
            out.append(0)
        else:
            r = round(v, sig - 1 - int(math.floor(math.log10(abs(v))))); out.append(int(r) if r == int(r) else r)
    return out


def sparse(a, dec=None):
    a = np.asarray(a, dtype=float)
    nz = np.flatnonzero(np.nan_to_num(a, nan=0) != 0)
    v = np.round(a[nz], dec) if dec is not None else a[nz]
    return {"sparse": len(a), "j": nz.tolist(), "v": [int(x) if x == int(x) else float(x) for x in v],
            "nulls": np.flatnonzero(np.isnan(a)).tolist()}


def hyper(path):
    hp = pd.read_csv(path)
    get = lambda pat: float(hp.loc[hp.term.str.contains(pat), "0.5quant"].iloc[0])   # noqa: E731
    return get("^size"), get("zero-probability")


def main():
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "contrib").mkdir(exist_ok=True)
    app = load_js(ROOT / "app/data/app_data.js")
    L = app["locs"]; N = len(L["id"])
    cm = pd.read_csv(CODES, dtype={"unique_id": str}).sort_values("index")
    if cm.code.tolist() != L["id"]:
        raise SystemExit("Locality codes don't match app_data.js")
    ids = cm.unique_id.tolist(); li_of = {u: i for i, u in enumerate(ids)}
    W = weeks_in_year(YEAR)
    weeks = [{"w": w, "start": str(week_start(YEAR, w)), "end": str(week_start(YEAR, w) + dt.timedelta(days=6))} for w in range(1, W + 1)]

    def grid(df, col, fill=np.nan):
        g = np.full(N * W, fill, dtype=float)
        d = df[df.unique_id.isin(li_of)]
        g[d.unique_id.map(li_of).to_numpy() * W + d.week.to_numpy() - 1] = d[col].to_numpy(dtype=float)
        return g

    # ---- the two runs ------------------------------------------------------------------------------------------
    pi = pd.read_csv(INLA_DIR / f"holdout_{YEAR}/All_predictions.csv.gz", dtype={"unique_id": str})
    pdl = pd.read_csv(DL_DIR / f"holdout_{YEAR}/All_predictions.csv.gz", dtype={"unique_id": str})
    size_i, p0_i = hyper(INLA_DIR / "All_locality_hyperpar.csv")
    size_d, p0_d = hyper(DL_DIR / "All_locality_hyperpar.csv")
    cases = grid(pdl, "cases"); lag1 = grid(pdl, "cases_lag1")
    irr = pd.read_csv(INLA_DIR / "All_locality.csv")
    irr = irr[~irr.term.str.match(r"^factor\(year\)|^\(Intercept\)$")]
    mon = next(m for m in app["models"] if "mining" in m["label"].lower() and m.get("irr") and "transformer" not in m["label"].lower())
    to_m = {"log_cases_m52": "log_cases_m12", "z_deforestation_change_52wk_period_primary": "z_deforestation_change_12mo_period_primary"}
    mi = {t: k for k, t in enumerate(mon["irr"]["term"])}
    irr_m = [[mon["irr"][c][mi[to_m.get(t, t)]] for c in ("est", "lo", "hi")] if to_m.get(t, t) in mi else None for t in irr.term]
    m_inla = {"label": LAB_I, "size": size_i, "p0": p0_i, "train_end": YEAR - 1, "insample": {str(YEAR): False},
              "years": {str(YEAR): {"mu": rnd(np.exp(grid(pi, "eta")), sig=4), "cases": sparse(cases), "lag1": sparse(lag1)}},
              "irr": {"term": irr.term.tolist(), "est": rnd(irr.IRR_median, sig=5), "lo": rnd(irr.IRR_lower, sig=5),
                      "hi": rnd(irr.IRR_upper, sig=5)},
              "irr_monthly": {"label": mon["label"], "v": irr_m}}
    m_dl = {"label": LAB_D, "size": size_d, "p0": p0_d, "train_end": YEAR - 1, "insample": {str(YEAR): False},
            "years": {str(YEAR): {"mu": rnd(np.exp(grid(pdl, "eta")), sig=4), "cases": sparse(cases), "lag1": sparse(lag1),
                                  "p0": rnd(grid(pdl, "p0"), dec=4)}}}

    # ---- INLA per-term contributions, per municipality ----------------------------------------------------------
    fc = INLA_DIR / f"holdout_{YEAR}/All_contributions.csv.gz"
    if fc.exists():
        cb = pd.read_csv(fc, dtype={"unique_id": str})
        cb = cb[cb.unique_id.isin(li_of)].copy(); cb["li"] = cb.unique_id.map(li_of)
        cterms = [c for c in cb.columns if c.startswith("c_")]
        coef = []
        for c in cterms:
            x = "x_" + c[2:]
            if x not in cb:
                coef.append(None); continue
            ok = np.abs(cb[x]) > 1e-9
            coef.append(float(np.format_float_positional(np.median(cb[c][ok] / cb[x][ok]), 6, unique=False, fractional=False)) if ok.any() else None)
        means = cb.groupby("week")[cterms].mean().sort_index()
        raw = ["temp_c_weekly_max_lag2", "precip_mm_weekly_total_lag2", "ONI_lag1"]
        mun = np.array(L["mun"])
        cb["mun"] = mun[cb.li.to_numpy()]
        for f in (OUT / "contrib").glob("mw_*.js"):
            f.unlink()
        for m_, sub in cb.sort_values(["li", "week"]).groupby("mun"):
            o = {"key": f"mw_{m_}", "li": sub.li.tolist(), "month": sub.week.tolist(),
                 "v": {c: rnd(sub[c], dec=4) for c in cterms + raw}}
            (OUT / "contrib" / f"mw_{m_}.js").write_text("window.CONTRIB_IN(" + json.dumps(o, separators=(",", ":")) + ");\n")
        m_inla["contrib"] = {"dir": "data/weekly/contrib", "key": "mw", "terms": cterms, "coef": coef,
                             "mean": [rnd(means[c], sig=5) for c in cterms]}
        print(f"INLA contributions: {len(cterms)} terms, {cb.mun.nunique()} municipality files")
    else:
        print(f"No {fc}: no INLA breakdown (cluster/weekly/run_contrib_weekly.sh)")
    write_js("app_data.js", "APP_DATA", {"created": dt.datetime.now().strftime("%Y-%m-%d %H:%M"), "buffer_km": app["buffer_km"],
             "public_mask": app.get("public_mask"), "per": W, "unit": "week", "year": YEAR, "weeks": weeks, "plan_offset_days": 1,
             "locs": L, "models": [m_inla, m_dl]})

    # ---- real time ----------------------------------------------------------------------------------------------
    ir = pd.read_csv(RTW / f"inla_realtime_{YEAR}.csv.gz", dtype={"unique_id": str})
    es = pd.read_csv(RTW / f"entered_share_{YEAR}.csv", dtype={"uf": str})
    win = grid(ir, "window_cases", fill=0)
    write_js("realtime.js", "REALTIME", {"created": dt.datetime.now().strftime("%Y-%m-%d %H:%M"), "year": YEAR, "days": [1],
             "months": list(range(1, W + 1)), "completeness_from": YEAR - 1,
             "entered_share": {UF[u]: round(float(f), 3) for u, f in zip(es.uf, es.entered) if u in UF and pd.notna(f)},
             "lag_rep": sparse(grid(ir, "lag_rep")), "lag_nc": sparse(grid(ir, "lag_nc"), dec=2),
             "window": {"start_day": 1, "j": np.flatnonzero(win > 0).tolist(), "n": win[win > 0].astype(int).tolist()}})
    write_js("realtime_mining.js", "REALTIME_MINING", {"label": LAB_I, "year": YEAR,
             "dnc": rnd(grid(ir, "d_other") + grid(ir, "d_nc"), dec=3), "draw": rnd(grid(ir, "d_other") + grid(ir, "d_rep"), dec=3)})
    frt = DL_DIR / f"realtime_{YEAR}/All_predictions.csv.gz"
    dr = pd.read_csv(frt, dtype={"unique_id": str}) if frt.exists() else None
    if dr is None:
        print(f"No {frt}: no transformer real time (dl/weekly/run_realtime_weekly.sh)")
    else:
        write_js("realtime_dl_mining.js", "REALTIME_DL_MINING", {"label": LAB_D, "year": YEAR,
                 "dnc": rnd(grid(dr, "eta_nc") - grid(dr, "eta_final"), dec=3), "draw": rnd(grid(dr, "eta_rep") - grid(dr, "eta_final"), dec=3),
                 "p0nc": rnd(grid(dr, "p0_nc"), dec=4), "p0raw": rnd(grid(dr, "p0_rep"), dec=4)})

    # ---- transformer effects -----------------------------------------------------------------------------------
    xj = DL_DIR / "explain_weekly.json"
    if xj.exists():
        X = json.loads(xj.read_text())
        xm = load_js(ROOT / "app/data/explain_dl_mining.js")
        X.update({"label": LAB_D, "year": YEAR, "dir": "data/weekly/contrib", "key": "dlw",
                  "monthly": {sub: {g: {"q": v["q"], "mean_abs": v["mean_abs"]} for g, v in xm["summary"][sub].items()} for sub in ("all", "top5")}})
        for sub in X["summary"].values():                   # the page reads monthly_mean_abs: one per period
            for v in sub.values():
                v["monthly_mean_abs"] = v.pop("weekly_mean_abs")
        write_js("explain_dl_mining.js", "EXPLAIN_DL_MINING", X)
        fe = DL_DIR / "explain_weekly_effects.npz"
        if fe.exists():
            z = np.load(fe, allow_pickle=True)
            pid = [str(u) for u in z["ids"]]; keep = np.array([u in li_of for u in pid])
            pli = np.array([li_of[u] for u, k in zip(pid, keep) if k])
            groups = [g for g, _ in X["groups"]] + ["total"]
            E = {g: z[g][keep].astype(float) for g in groups}
            mun = np.array(L["mun"])[pli]
            for f in (OUT / "contrib").glob("dlw_*.js"):
                f.unlink()
            for m_ in np.unique(mun):
                r = np.flatnonzero(mun == m_); r = r[np.argsort(pli[r], kind="stable")]
                o = {"key": f"dlw_{m_}", "li": np.repeat(pli[r], W).tolist(), "month": np.tile(np.arange(1, W + 1), len(r)).tolist(),
                     "v": {g: rnd(E[g][r].ravel(), dec=3) for g in groups}}
                (OUT / "contrib" / f"dlw_{m_}.js").write_text("window.CONTRIB_IN(" + json.dumps(o, separators=(",", ":")) + ");\n")
            print(f"Transformer effects: {len(np.unique(mun))} municipality files")

    # ---- comparison ----------------------------------------------------------------------------------------------
    def mode(f):
        b = pd.read_csv(f)
        meta = dict(zip(b[b.metric == "meta"].rule, b[b.metric == "meta"].estimate))

        def pick(metric):
            out = {}
            for r, g in b[b.metric == metric].groupby("rule", sort=False):
                g = g.sort_values("budget")
                out[r] = {"budget": g.budget.tolist(), "est": g.estimate.tolist(), "lo": g.lo95.tolist(), "hi": g.hi95.tolist(),
                          **({"above0": g.share_reps_above_0.tolist()} if "share_reps_above_0" in g and g.share_reps_above_0.notna().any() else {})}
            return out
        return {"reps": int(meta["resamples"]), "municipalities": int(meta["municipalities"]), "source": f.name,
                "rules": b[b.metric == "rule_order"].sort_values("estimate").rule.tolist(),
                "pairs": b[b.metric == "pair_order"].sort_values("estimate").rule.tolist(),
                "share": pick("share"), "share_diff": pick("share_diff"),
                "fit": {f"{r.metric}.{r.rule}": {"est": r.estimate, "lo": r.lo95, "hi": r.hi95}
                        for r in b[b.metric.isin(["nll", "nll_diff", "pred_over_obs"])].itertuples()}}
    modes = {}
    fr = ROOT / f"results/weekly/bootstrap_realtime_{YEAR}.csv"
    if fr.exists():
        modes["realtime"] = mode(fr)
    modes["hindsight"] = mode(ROOT / f"results/weekly/bootstrap_{YEAR}.csv")
    fn = ROOT / f"results/weekly/nowcast_draws_{YEAR}.csv"
    nowcast = None
    if fn.exists():
        n = pd.read_csv(fn)
        nowcast = {"draws": int(n.draws.iloc[0]), "source": fn.name,
                   "models": {m: {c: g[c].tolist() for c in g.columns if c not in ("model", "draws")} for m, g in n.groupby("model", sort=False)}}
    cmo = load_js(ROOT / "app/data/compare_mining.js")
    write_js("compare_mining.js", "COMPARE_MINING", {"year": YEAR, "created": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
             "best_epoch": json.loads((DL_DIR / "run.json").read_text())["best_epoch"], "mining": True, "modes": modes,
             "nowcast": nowcast, "monthly": {m: cmo["modes"][m] for m in ("realtime", "hindsight") if m in cmo["modes"]}})


if __name__ == "__main__":
    main()
