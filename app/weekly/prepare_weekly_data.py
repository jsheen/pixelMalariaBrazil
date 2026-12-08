"""Weekly hold-out results -> app/data/weekly.js for app/weekly.html (the page's "Weekly" view).

    python3 app/weekly/prepare_weekly_data.py

Reads the two weekly hold-out runs (fitted to epi years 2004-2023, predicting 2024 out of sample, with case lags and
mining; cluster/weekly/ and dl/weekly/):
  INLA         results/weekly/holdout_2km/train2023_fixrho/holdout_2024/All_predictions.csv.gz
  transformer  results/weekly/dl/train2023_mining/holdout_2024/All_predictions.csv.gz
and the summaries: results/weekly/compare_2024.csv (dl/weekly/compare_weekly.py), the weekly INLA effects
(All_locality.csv). For reference it also takes from the monthly page's data: the localities' codes and positions
(app/data/app_data.js, so a locality has the same code on both pages), the monthly INLA-with-mining effects and the
monthly hindsight comparison (app/data/compare_mining.js).

Writes app/data/weekly.js (window.WEEKLY): holds observed cases per locality-week, so it stays in app/data/ (not
committed). app/weekly/build_public_weekly.py makes the public copy without them.
"""
import csv
import datetime as dt
import json
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline/weekly"))
from epiweek import week_start, weeks_in_year  # noqa: E402

YEAR = 2024
RUNS = [("INLA (case lags + mining)", "inla", ROOT / "results/weekly/holdout_2km/train2023_fixrho"),
        ("Transformer (mining)", "dl", ROOT / "results/weekly/dl/train2023_mining")]
CODES = Path("~/pixelMalariaBrazil_secrets/app_locality_codes.csv").expanduser()
APP_DATA = ROOT / "app/data/app_data.js"
COMPARE_MONTHLY = ROOT / "app/data/compare_mining.js"
OUT = ROOT / "app/data/weekly.js"


def load_js(path):
    s = path.read_text()
    return json.loads(s[s.index("{"): s.rindex("}") + 1])


def sig(v, n=4):
    if v is None or (isinstance(v, float) and math.isnan(v)) or v == 0:
        return None if v is None or (isinstance(v, float) and math.isnan(v)) else 0
    return round(v, n - 1 - int(math.floor(math.log10(abs(v)))))


def main():
    app = load_js(APP_DATA)
    L = app["locs"]
    code_of = {}
    with open(CODES) as f:
        for r in csv.DictReader(f):
            code_of[r["unique_id"]] = int(r["index"])

    preds = {}
    for label, kind, d in RUNS:
        p = pd.read_csv(d / f"holdout_{YEAR}/All_predictions.csv.gz", dtype={"unique_id": str})
        preds[kind] = p
        print(f"{label}: {len(p):,} rows, {p.unique_id.nunique():,} localities, weeks {p.week.min()}-{p.week.max()}")
    ids = sorted(set().union(*[set(p.unique_id) for p in preds.values()]))
    missing = [u for u in ids if u not in code_of]
    if missing:                                         # not on the monthly page (no code or public position): left out
        rows = sum(int((p.unique_id.isin(missing)).sum()) for p in preds.values())
        print(f"Left out: {len(missing)} localities not on the monthly page ({rows} prediction rows)")
        ids = [u for u in ids if u in code_of]
        preds = {k: p[p.unique_id.isin(ids)] for k, p in preds.items()}
    ai = [code_of[u] for u in ids]                      # index into the monthly page's locality arrays
    pos = {u: k for k, u in enumerate(ids)}
    W = weeks_in_year(YEAR)
    n = len(ids)

    def grid(df, col, digits=None):
        out = [None] * (n * W)
        for u, w, v in zip(df.unique_id, df.week, df[col]):
            out[pos[u] * W + int(w) - 1] = (sig(float(v), digits) if digits else int(v))
        return out

    models = []
    for label, kind, d in RUNS:
        models.append({"label": label, "kind": kind, "exp": grid(preds[kind], "expected", 4)})
    # observed cases and last week's cases: the same in both runs where both predict (checked by compare_weekly.py)
    obs = pd.concat([preds["dl"][["unique_id", "week", "cases", "cases_lag1"]],
                     preds["inla"][["unique_id", "week", "cases", "cases_lag1"]]]).drop_duplicates(["unique_id", "week"])
    obs = obs.dropna(subset=["cases_lag1"])

    weeks = []
    for w in range(1, W + 1):
        s = week_start(YEAR, w)
        weeks.append({"w": w, "start": s.isoformat(), "end": (s + dt.timedelta(days=6)).isoformat()})

    # effects: weekly INLA fit, and the monthly INLA fit with mining (same terms, week for month)
    irr = pd.read_csv(RUNS[0][2] / "All_locality.csv")
    irr = irr[~irr.term.str.match(r"^factor\(year\)|^\(Intercept\)$")]
    mon = next((m for m in app["models"] if "mining" in m["label"].lower() and "irr" in m and "transformer" not in m["label"].lower()), None)
    to_monthly = {"log_cases_m52": "log_cases_m12", "z_deforestation_change_52wk_period_primary": "z_deforestation_change_12mo_period_primary"}
    effects = {"term": irr.term.tolist(), "est": [sig(v, 4) for v in irr.IRR_median], "lo": [sig(v, 4) for v in irr.IRR_lower],
               "hi": [sig(v, 4) for v in irr.IRR_upper], "monthly_label": mon["label"] if mon else None,
               "monthly": []}
    if mon:
        mi = {t: k for k, t in enumerate(mon["irr"]["term"])}
        for t in irr.term:
            k = mi.get(to_monthly.get(t, t))
            effects["monthly"].append(None if k is None else [mon["irr"]["est"][k], mon["irr"]["lo"][k], mon["irr"]["hi"][k]])

    # comparison: weekly scores (compare_weekly.py) and the monthly hindsight scores of the page's Compare tab
    c = pd.read_csv(ROOT / "results/weekly/compare_2024.csv")
    cap = c[c.metric == "share_cases"]
    rules = list(dict.fromkeys(cap.rule))
    budgets = sorted(cap.budget.unique().tolist())
    weekly_share = {r: [sig(cap[(cap.rule == r) & (cap.budget == b)].share_cases.iloc[0], 4) for b in budgets] for r in rules}
    fit = c[c.metric != "share_cases"]
    fit_tab = {m: {r.metric: round(float(r.value), 4) for r in fit[fit.rule == m].itertuples()} for m in fit.rule.unique()}
    cm = load_js(COMPARE_MONTHLY)["modes"]["hindsight"]
    mlab = {"INLA (case lags)": "INLA (case lags + mining)", "Transformer": "Transformer (mining)"}   # the page's runs with mining
    monthly_share = {mlab.get(r, r): {"budget": v["budget"], **{k: [sig(x, 4) for x in v[k]] for k in ("est", "lo", "hi") if k in v}}
                     for r, v in cm["share"].items()}

    # bootstrap intervals over municipalities (dl/weekly/bootstrap_weekly.py), in the monthly Compare tab's format
    boot = None
    bf = ROOT / "results/weekly/bootstrap_2024.csv"
    if bf.exists():
        b = pd.read_csv(bf)
        meta = dict(zip(b[b.metric == "meta"].rule, b[b.metric == "meta"].estimate))
        def curves(metric):
            x = b[b.metric == metric]
            return {r: {"budget": g.budget.tolist(), "est": [sig(v, 4) for v in g.estimate], "lo": [sig(v, 4) for v in g.lo95],
                        "hi": [sig(v, 4) for v in g.hi95]} for r, g in x.sort_values("budget").groupby("rule", sort=False)}
        fitb = {f"{r.metric}.{r.rule}": {"est": sig(r.estimate, 4), "lo": sig(r.lo95, 4), "hi": sig(r.hi95, 4)}
                for r in b[b.metric.isin(["nll", "pred_over_obs", "nll_diff"])].itertuples()}
        boot = {"reps": int(meta["resamples"]), "municipalities": int(meta["municipalities"]),
                "rules": b[b.metric == "rule_order"].sort_values("estimate").rule.tolist(),
                "pairs": b[b.metric == "pair_order"].sort_values("estimate").rule.tolist(),
                "share": curves("share"), "share_diff": curves("share_diff"), "fit": fitb}
    else:
        print(f"No {bf}: run dl/weekly/bootstrap_weekly.py for the Compare tab's intervals")

    # transformer effects (dl/weekly/explain_weekly.py), with the monthly run's for reference (dl/explain_holdout.py)
    xdl = None
    xf = RUNS[1][2] / "explain_weekly.json"
    if xf.exists():
        xdl = json.loads(xf.read_text())
        xm = load_js(ROOT / "app/data/explain_dl_mining.js") if (ROOT / "app/data/explain_dl_mining.js").exists() else None
        if xm:
            xdl["monthly"] = {sub: {g: {"q": v["q"], "mean_abs": v["mean_abs"]} for g, v in xm["summary"][sub].items()}
                              for sub in ("all", "top5")}
    else:
        print(f"No {xf}: run dl/weekly/explain_weekly.py for the transformer's effects")

    out = {"created": dt.datetime.now().strftime("%Y-%m-%d %H:%M"), "year": YEAR, "train_end": YEAR - 1, "weeks": weeks,
           "locs": {"id": [L["id"][k] for k in ai], "state": [L["state"][k] for k in ai], "mun": [L["mun"][k] for k in ai],
                    "lat": [L["lat"][k] for k in ai], "lon": [L["lon"][k] for k in ai],
                    "lat_pub": [L["lat_pub"][k] for k in ai], "lon_pub": [L["lon_pub"][k] for k in ai]},
           "models": models, "cases": grid(obs, "cases"), "lag1": grid(obs, "cases_lag1"),
           "effects": effects, "explain_dl": xdl,
           "compare": {"budgets": budgets, "weekly": weekly_share, "fit": fit_tab, "monthly": monthly_share, "boot": boot,
                       "monthly_municipalities": int(cm["municipalities"]), "monthly_reps": int(cm["reps"])}}
    OUT.write_text("window.WEEKLY = " + json.dumps(out, separators=(",", ":"), allow_nan=False) + ";\n")
    print(f"Wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB): {n:,} localities x {W} weeks, {len(models)} models")


if __name__ == "__main__":
    main()
