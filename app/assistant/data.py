"""Model outputs for the targeting assistant, computed the way app/index.html computes them.

Reads the private page's data (app/data/, never committed) and reproduces the Targeting tab in real time on the
10th (S.rt = 10): last month's cases as entered by the 10th plus the nowcast feed the model's case-history terms
(RT.dnc: change in log mu), the zero part comes from the real-time run where it has one (p0nc), and the expected
count is the hurdle-NB mean (1 - p0) mu / (1 - (s/(s+mu))^s). Localities are ranked by expected cases, per month,
within the chosen state (or all states). Each tool below returns a JSON-ready dict for the assistant.
"""
import functools
import json
import math
import unicodedata
from pathlib import Path

import numpy as np

APP = Path(__file__).resolve().parent.parent
DATA = APP / "data"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
DEFAULT_MODEL = "INLA zinb2 + mining + neighbours (fit to 2023)"
RT_DAY = 10

# "why this locality" labels, as in app/index.html (CT)
CT = {
    "c_log_cases_lag1": "Cases last month",
    "c_log_cases_m12": "Mean cases, past 12 months",
    "c_zero_lag1": "No cases last month",
    "c_case_history": "Case history (last month and past 12 months)",
    "c_case_history_mining": "Case history, cases nearby and mining nearby",
    "c_locality": "Locality effect (persistent local risk, from the fit)",
    "c_z_primary_prop_lag1": "Primary deforestation, last month",
    "c_z_secondary_prop_lag1": "Secondary deforestation, last month",
    "c_z_deforestation_change_12mo_period_primary": "12-month change, primary deforestation",
    "c_z_deforestation_change_52wk_period_primary": "52-week change, primary deforestation",
    "c_z_forest_area_prop": "Forest area",
    "c_z_primary_prop_lag1:z_forest_area_prop": "Primary deforestation x forest area",
    "c_z_edge_change_lag1": "Forest edge change",
    "c_z_protected_prop": "Protected area",
    "c_z_population": "Population",
    "c_z_unpaved_km": "Unpaved roads",
    "c_z_paved_km": "Paved roads",
    "c_z_mine_map_w10": "Garimpo nearby (previous year's map)",
    "c_z_mine_alerta_w10": "New illegal-mining clearings nearby, past 12 months",
    "c_z_nb10_log_lag1": "Cases in localities within 10 km, last month",
    "c_z_nb10_change": "Change in cases within 10 km, from the month before",
    "c_tmax_grouped": "Temperature (last month)",
    "c_ptot_grouped": "Rainfall (last month)",
    "c_ONI_grouped": "El Nino (ONI, last month)",
    "c_month_control_cosine": "Season",
    "c_year": "Year effect",
    "c_(Intercept)": "Intercept",
}
# INLA terms whose inputs are replaced by what was known on the 10th (cases as entered + nowcast, cases nearby,
# Alerta deforestation and illegal mining published by then, the previous year's forest, population and edge maps):
# the contribution files hold their FINAL values, so the assistant gets them only as one real-time total (+ dnc)
REPLACED = {"c_log_cases_lag1", "c_log_cases_m12", "c_zero_lag1", "c_z_nb10_log_lag1", "c_z_nb10_change",
            "c_z_forest_area_prop", "c_z_population", "c_z_edge_change_lag1", "c_z_primary_prop_lag1",
            "c_z_secondary_prop_lag1", "c_z_deforestation_change_12mo_period_primary",
            "c_z_deforestation_change_52wk_period_primary",
            "c_z_primary_prop_lag1:z_forest_area_prop", "c_z_mine_alerta_w10",
            "c_case_history", "c_case_history_mining"}   # the public build's merged terms
RT_GROUP_DL = "Recent cases, cases nearby, forest, population and mining (as known on the planning day, approximate)"
# per-input real-time terms (app/assistant/realtime_parts_zinb2_nb.R -> app/data/realtime_parts_mining.js)
PARTS_FILE = APP / "data" / "realtime_parts_mining.js"
PART_LABEL = {"cases": "Cases here: last month and past 12 months (as entered + nowcast)",
              "cases_last": "Cases here last month (as entered + nowcast)",          # realtime_parts_split_*.R
              "cases_early": "Cases here, mean of the past 12 months (as entered + nowcast)",
              "nearby": "Cases in nearby localities (as entered + nowcast)",
              "forest": "Forest area (last year's map)", "pop": "Population (last year's map)",
              "edge": "Forest edge change (latest known)",
              "defo": "Deforestation (alerts published by the planning day)",
              "mining": "Illegal-mining alerts (published by the planning day)"}
REALTIME_SUFFIX = {"cases_last": " (as entered + nowcast)", "cases_early": " (as entered + nowcast)",
                   "neighbours": " (as entered + nowcast)", "mining": " (alerts published by the planning day)",
                   "forest": " (as known on the planning day)", "population": " (last year's map)"}
RT_GROUP = "Case history, cases nearby, deforestation, mining alerts, forest and population (as known on the planning day)"
# transformer input groups that don't change between final and real-time inputs
DL_UNCHANGED = {"temp", "precip", "state", "loc", "access"}
SAME = {"c_(Intercept)", "c_year", "c_month_control_cosine", "c_ONI_grouped"}   # identical for every locality in a month


def unsparse(o):
    """The weekly build stores long, mostly-constant arrays as {sparse: length, j: [...], v: [...], fill, nulls}
    (app/weekly/make_weekly_html.py); expand them as the weekly page does."""
    if isinstance(o, list):
        return [unsparse(x) for x in o]
    if isinstance(o, dict):
        if "sparse" in o and isinstance(o.get("j"), list):
            a = [o.get("fill", 0)] * o["sparse"]
            for j, v in zip(o["j"], o["v"]):
                a[j] = v
            for j in o.get("nulls", []):
                a[j] = None
            return a
        return {k: unsparse(v) for k, v in o.items()}
    return o


def load_js(name, d=None):
    s = ((d or DATA) / name).read_text(encoding="utf-8")
    s = s[s.index("=") + 1:].strip()
    return unsparse(json.loads(s[:-1] if s.endswith(";") else s))


@functools.lru_cache(maxsize=32)
def load_contrib(key, d=None):
    p = (d or DATA) / "contrib" / f"{key}.js"
    if not p.exists():
        return None
    s = p.read_text(encoding="utf-8")
    return json.loads(s[s.index("(") + 1:s.rindex(")")])


def arr(v):
    return np.array([np.nan if x is None else x for x in v], dtype=float)


def fold(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)).lower().strip()


def rx(x):
    """Expected cases as shown to the inspector: whole numbers from 1 up, two decimals below 1."""
    x = r2(x)
    return x if x is None or x < 1 else int(round(x))


def r2(x, d=2):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), d)


class Store:
    def __init__(self, data_dir=None, public=False):
        """data_dir: app/data (private, default) or the public build's data/ (app/build_public.py), with public=True:
        then no case counts, no mining, no case history leave the store, as on the public page."""
        self.dir, self.public = Path(data_dir) if data_dir else DATA, public
        # weekly data (data/weekly/) shares the boundary and delay files with the monthly data one folder up
        lj = lambda n: load_js(n, self.dir if (self.dir / n).exists() or self.dir.name != "weekly" else self.dir.parent)
        D = lj("app_data.js")
        L = D["locs"]
        self.P, self.unit = int(D.get("per", 12)), D.get("unit", "month")      # 12 months or 52 epi weeks
        self.weeks = D.get("weeks")
        self.ids = L["id"]
        self.N = len(self.ids)
        self.idx = {k: i for i, k in enumerate(self.ids)}
        self.mun = np.array(L["mun"])
        self.state = np.array(L["state"])
        self.lat, self.lon = L["lat"], L["lon"]
        self.latr, self.lonr = np.radians(np.array(self.lat)), np.radians(np.array(self.lon))
        # only the runs with the mining inputs: INLA zinb2 + mining + neighbours, transformer + mining + neighbours
        self.models = [m for m in D["models"] if "mining" in m["label"].lower()]
        self.labels = [m["label"] for m in self.models]
        self.RT = lj("realtime.js")
        self.rt_extra = {"mining": lj("realtime_mining.js")}
        munis = lj("munis.js")
        self.mun_name = {int(f["properties"]["code_muni"]) // 10: f["properties"]["name_muni"] for f in munis["features"]}
        self.history = set() if public else set(lj("history.js")["ids"])
        self.compare = lj("compare_mining.js")
        self.delays = lj("delays.js")
        names = [n for n in ("explain_dl.js", "explain_dl_mining.js") if (self.dir / n).exists()]
        self.explain = {x["label"]: x for x in map(lj, names)}
        self.states = sorted(set(L["state"]))
        # mining within the 2 km buffer: MapBiomas Alerta clearings by detection month, and garimpo on the previous
        # year's MapBiomas map (app/prepare_mining_data.py)
        M = lj("mining.js") if not public else {"i": [], "y": [], "m": [], "ill": [], "n": [], "ha": [], "pub": [],
                                                 "g": {"map_year": None, "i": [], "ha": []}}
        self.alerts = {}
        for k, i in enumerate(M["i"]):
            self.alerts.setdefault(i, []).append({"year": M["y"][k], "month": M["m"][k], "illegal_mining": bool(M["ill"][k]),
                                                  "alerts": M["n"][k], "ha": M["ha"][k], "published": M["pub"][k]})
        self.garimpo_year = M["g"]["map_year"]
        self.garimpo = dict(zip(M["g"]["i"], M["g"]["ha"]))
        self._calc = {}
        # separate real-time terms per input, for the monthly INLA mining run (a private file; optional)
        self.parts, self._pmean = None, {}
        pf = PARTS_FILE if self.unit == "month" else PARTS_FILE.parent / "weekly" / PARTS_FILE.name
        if pf.exists():      # weekly: realtime_parts_weekly_zinb2_nb.R -> app/data/weekly/
            R = load_js(pf.name, pf.parent)
            if R.get("label") in self.labels:
                self.parts = (self.labels.index(R["label"]), {k: arr(v) for k, v in R["parts"].items()})

    def plabel(self, p):
        """'Mar 2024', or for weekly data 'week 5 of 2024 (Jan 28 - Feb 3)'."""
        if self.unit != "week":
            return f"{MONTHS[p - 1]} {self.RT['year']}"
        w = self.weeks[p - 1]
        f = lambda d: f"{MONTHS[int(d[5:7]) - 1]} {int(d[8:10])}"
        return f"week {p} of {self.RT['year']} ({f(w['start'])} - {f(w['end'])})"

    def term_label(self, t):
        lab = CT.get(t, t)
        return lab.replace("(last month)", "(two weeks before)") if self.unit == "week" and t != "c_ONI_grouped" else lab

    @property
    def plan_day(self):
        return "the Monday" if self.unit == "week" else "the 10th"

    # ---------- per-model arrays (cached) ----------
    def model_index(self, label):
        if label is None:      # the default run, or the first (INLA) in data without it (weekly)
            label = DEFAULT_MODEL if DEFAULT_MODEL in self.labels else self.labels[0]
        if label in self.labels:
            return self.labels.index(label)
        hits = [i for i, l in enumerate(self.labels) if fold(label) in fold(l)]
        if len(hits) == 1:
            return hits[0]
        raise ValueError(f"Unknown model '{label}'. Choose one of: {self.labels}")

    def rt_src(self, m):
        lab = m["label"]
        if "transformer" in lab.lower():
            name = "realtime_dl_mining.js" if "mining" in lab.lower() else "realtime_dl.js"
            if name not in self.rt_extra:
                self.rt_extra[name] = load_js(name, self.dir)
            src = self.rt_extra[name]
            return src if src.get("label") == lab else None
        if not m.get("contrib"):
            return None
        if "mining" in lab.lower():
            src = self.rt_extra["mining"]
            return src if src.get("label") == lab else None
        return self.RT

    def calc(self, mi):
        if mi in self._calc:
            return self._calc[mi]
        m = self.models[mi]
        y = m["years"][str(self.RT["year"])]
        mu, final = arr(y["mu"]), arr(y["lag1"])
        p0 = arr(y["p0"]) if "p0" in y else np.full(mu.shape, m["p0"])
        nowcast, reported = final.copy(), np.full(mu.shape, np.nan)
        src = self.rt_src(m)
        if src is not None:
            dnc, lag_nc = arr(src["dnc"]), arr(self.RT["lag_nc"])
            ok = ~np.isnan(dnc) & ~np.isnan(lag_nc)
            mu[ok] *= np.exp(dnc[ok])
            nowcast[ok] = lag_nc[ok]
            reported[ok] = arr(self.RT["lag_rep"])[ok]
            if "p0nc" in src:
                p = arr(src["p0nc"])
                use = ok & ~np.isnan(p)
                p0[use] = p[use]
        s = m["size"]
        with np.errstate(invalid="ignore", divide="ignore"):
            exp = (1 - p0) * mu / -np.expm1(-s * np.log1p(mu / s))
        # cases in the planning window (the 10th to the 9th of the next month): hindsight, not known when planning
        cases = arr(y["cases"])
        obs = np.where(np.isnan(cases), np.nan, 0.0)
        W = self.RT.get("window")
        if W and W["j"]:
            obs[np.array(W["j"])] = np.array(W["n"], dtype=float)
        out = {"exp": exp, "nowcast": nowcast, "reported": reported, "final": final, "obs": obs, "live": src is not None,
               "dnc": arr(src["dnc"]) if src is not None else np.full(mu.shape, np.nan)}
        self._calc[mi] = out
        return out

    def order(self, mi, month, state=None):
        """Locality indices with a prediction in this month, by expected cases (highest first)."""
        e = self.calc(mi)["exp"][month - 1::self.P]
        keep = ~np.isnan(e)
        if state:
            keep &= self.state == state
        ii = np.nonzero(keep)[0]
        return ii[np.argsort(-e[ii], kind="stable")]

    def check(self, month, state):
        if not isinstance(month, int) or not 1 <= month <= self.P:
            raise ValueError(f"{self.unit} must be 1-{self.P}")
        if state and state not in self.states:
            hit = [s for s in self.states if fold(s) == fold(state)]
            if not hit:
                raise ValueError(f"Unknown state '{state}'. States: {self.states}")
            state = hit[0]
        return state or None

    def row(self, mi, i, month, rank=None):
        C, j = self.calc(mi), i * self.P + month - 1
        r = {"locality": self.ids[i], "state": str(self.state[i]),
             "municipality": self.mun_name.get(int(self.mun[i]), f"municipality {int(self.mun[i])}"),
             "expected_cases": rx(C["exp"][j]),
             "last_month_cases_entered_by_10th": r2(C["reported"][j], 0),
             "last_month_cases_with_nowcast": r2(C["nowcast"][j], 1),
             "had_cases_2019_2023": self.ids[i] in self.history}
        if self.public:
            r = {k: v for k, v in r.items() if k in ("locality", "state", "municipality", "expected_cases")}
        if rank is not None:
            r = {"rank": rank, **r}
        return r

    # ---------- tools ----------
    def top_localities(self, month, state=None, n=20, model=None):
        mi, state = self.model_index(model), self.check(month, state)
        n = max(1, min(int(n), 100))
        o = self.order(mi, month, state)
        e = self.calc(mi)["exp"][month - 1::self.P]
        rows = [self.row(mi, int(i), month, k + 1) for k, i in enumerate(o[:n])]
        return {"model": self.labels[mi], "month": self.plabel(month), "scope": state or "all states",
                "localities_with_a_prediction": int(len(o)),
                "expected_cases_in_list": r2(e[o[:n]].sum(), 1), "expected_cases_in_scope": r2(e[o].sum(), 1),
                "rows": rows}

    def list_localities(self, month, state=None, model=None, bounds=None, municipality=None, codes=None,
                        n=100, offset=0, factors=3):
        """Every locality in an area (scope, map view, municipality or a list of codes), by expected cases, with each
        one's rank in the scope and its strongest risk factors vs a typical locality."""
        mi, state = self.model_index(model), self.check(month, state)
        o = self.order(mi, month, state)
        rank = {int(i): k + 1 for k, i in enumerate(o)}
        keep = o
        if codes:
            want = {self.idx[c] for c in (str(x).strip().upper() for x in codes) if c in self.idx}
            keep = [i for i in keep if int(i) in want]
        if municipality:
            f = fold(str(municipality).split(",")[0])
            mc = {c for c, x in self.mun_name.items() if fold(x) == f}
            if not mc:
                raise ValueError(f"No municipality '{municipality}'.")
            keep = [i for i in keep if int(self.mun[i]) in mc]
        if bounds:
            la, lo = np.asarray(self.lat, dtype=float), np.asarray(self.lon, dtype=float)
            keep = [i for i in keep if bounds["south"] <= la[i] <= bounds["north"] and bounds["west"] <= lo[i] <= bounds["east"]]
        e = self.calc(mi)["exp"][month - 1::self.P]
        n, offset = max(1, min(int(n), 300)), max(0, int(offset))
        rows = []
        for i in keep[offset:offset + n]:
            i = int(i)
            r = self.row(mi, i, month, rank[i])
            w = self.why(mi, i, month)
            top = (w.get("terms") or w.get("groups") or [])[:max(0, int(factors))]
            r["top_factors"] = [f"{x.get('term') or x.get('input_group')} x{x['times_typical_locality']}" for x in top]
            rows.append(r)
        return {"model": self.labels[mi], "month": self.plabel(month), "scope": state or "all states",
                "localities_in_area": len(keep), "expected_cases_in_area": r2(float(np.nansum(e[np.array(keep, dtype=int)])) if len(keep) else 0.0, 1),
                "showing": f"{offset + 1}-{offset + len(rows)} of {len(keep)} (by expected cases; page with offset)",
                "top_factors_note": "Each factor multiplies the locality's predicted risk vs a typical locality this period.",
                "rows": rows}

    def get_locality(self, locality, month, state=None, model=None):
        mi, state = self.model_index(model), self.check(month, state)
        i = self.idx.get(str(locality).strip().upper())
        if i is None:
            raise ValueError(f"No locality '{locality}'. Localities are coded like L14288.")
        o = list(self.order(mi, month, state))
        o_all = list(self.order(mi, month, None))
        out = {"model": self.labels[mi], "month": self.plabel(month),
               **self.row(mi, i, month),
               "rank_in_scope": (o.index(i) + 1) if i in o else None, "scope": state or "all states",
               "localities_in_scope": len(o),
               "rank_in_all_states": (o_all.index(i) + 1) if i in o_all else None,
               "localities_in_all_states": len(o_all)}
        if i in o:
            out["rank_in_own_state"] = list(self.order(mi, month, str(self.state[i]))).index(i) + 1
        if not self.public:
            out["mining_within_2km"] = self.mining(i, month)
        out["why"] = self.why(mi, i, month)
        return out

    def why(self, mi, i, month):
        m, mun = self.models[mi], int(self.mun[i])
        if m.get("contrib"):
            C = m["contrib"]
            o = load_contrib(f"{C['key']}_{mun}", self.dir)
            k = self._find(o, i, month)
            if k is None:
                return {"note": "No breakdown for this locality and month."}
            dnc = self.calc(mi)["dnc"][i * self.P + month - 1]
            live = not np.isnan(dnc)
            rows, rt = [], 0.0
            for ti, t in enumerate(C["terms"]):
                if t in SAME or t not in o["v"]:
                    continue
                if live and t in REPLACED:
                    rt += o["v"][t][k]
                    continue
                d = o["v"][t][k] - C["mean"][ti][month - 1]
                if abs(d) >= 0.005:
                    rows.append((abs(d), {"term": self.term_label(t), "times_typical_locality": r2(math.exp(d), 2)}))
            j = i * self.P + month - 1
            if live and self.parts and self.parts[0] == mi and not np.isnan(next(iter(self.parts[1].values()))[j]):
                for p, a in self.parts[1].items():      # each input as known on the planning day, vs the month's average
                    if (p, month) not in self._pmean:
                        self._pmean[(p, month)] = float(np.nanmean(a[month - 1::self.P]))
                    d = a[j] - self._pmean[(p, month)]
                    if abs(d) >= 0.005:
                        lab = PART_LABEL[p] if self.unit == "month" else PART_LABEL[p].replace(
                            "last month", "last week").replace("past 12 months", "past 52 weeks")
                        rows.append((abs(d), {"term": lab, "times_typical_locality": r2(math.exp(d), 2)}))
            elif live:    # the replaced terms as the model used them on the 10th, vs the typical locality's, also real time
                d = rt + dnc - self.rt_mean(mi, month)
                rows.append((abs(d), {"term": RT_GROUP, "times_typical_locality": r2(math.exp(d), 2)}))
            rows.sort(key=lambda x: -x[0])
            v = o["v"]
            return {"how_to_read": "Each term multiplies this locality's predicted risk relative to a typical locality this "
                                   "month (above 1 raises, below 1 lowers), using only what was known on the planning day: "
                                   "cases as entered plus the nowcast, alerts published by then, last year's maps.",
                    "terms": [r for _, r in rows],
                    "climate": ({"max_temp_c_last_month": r2(v["temp_c_monthly_max_lag1"][k], 1),
                                 "rain_mm_last_month": r2(v["precip_mm_monthly_total_lag1"][k], 0)}
                                if "temp_c_monthly_max_lag1" in v else
                                {"max_temp_c_two_weeks_before": r2(v["temp_c_weekly_max_lag2"][k], 1),
                                 "rain_mm_two_weeks_before": r2(v["precip_mm_weekly_total_lag2"][k], 0)})
                               | {"ONI_last_month": r2(v["ONI_lag1"][k], 2)}}
        # the transformer's breakdown redone on the inputs as known on the planning day (explain_realtime_dl.py)
        D = self.parts_dl()
        if D and D["label"] == m["label"]:
            j = i * self.P + month - 1
            rows = [(abs(D["v"][g][j]), {"input_group": (lab.replace("last month", "last week").replace("months before", "weeks before")
                                                          if self.unit == "week" else lab) + REALTIME_SUFFIX.get(g, ""),
                                         "times_typical_locality": r2(math.exp(D["v"][g][j]), 2)})
                    for g, lab in D["groups"] if not np.isnan(D["v"][g][j]) and abs(D["v"][g][j]) >= 0.01]
            if rows:
                rows.sort(key=lambda x: -x[0])
                return {"how_to_read": "Effect of setting each input group to a typical locality's, with the transformer run on "
                                       "the inputs as known on the planning day (cases and cases nearby as entered plus the "
                                       "nowcast, alerts published by then, last year's maps). Effects don't add up exactly: "
                                       "the inputs interact.",
                        "groups": [r for _, r in rows]}
        X = self.explain.get(m["label"])
        if not X:
            return {"note": "No breakdown for this model run."}
        o = load_contrib(f"{X['key']}_{mun}", self.dir)
        k = self._find(o, i, month)
        if k is None:
            return {"note": "No breakdown for this locality and month."}
        v = o["v"]
        rows = [(abs(v[g][k]), {"input_group": lab, "times_typical_locality": r2(math.exp(v[g][k]), 2)})
                for g, lab in X["groups"] if g in v and g in DL_UNCHANGED and abs(v[g][k]) >= 0.01]
        # the other groups (cases, cases nearby, forest, population, mining) as one factor, as known on the planning day:
        # the whole-prediction effect vs a typical locality, moved by the real-time change (dnc), minus the groups above.
        # Approximate: the transformer's group effects don't add up exactly.
        dnc = self.calc(mi)["dnc"][i * self.P + month - 1]
        if "total" in v and not np.isnan(dnc):
            d = v["total"][k] + dnc - sum(v[g][k] for g, _ in X["groups"] if g in v and g in DL_UNCHANGED)
            rows.append((abs(d), {"input_group": RT_GROUP_DL, "times_typical_locality": r2(math.exp(d), 2), "approximate": True}))
        rows.sort(key=lambda x: -x[0])
        return {"how_to_read": "Effect of setting each input group to a typical locality's (transformer). Climate, state, roads "
                               "and protected areas and the locality effect are the same on the planning day as later. Cases, cases "
                               "nearby, forest, population and mining are one approximate factor as known on the planning day "
                               "(with the nowcast): their separate effects were only worked out with later data.",
                "groups": [r for _, r in rows]}

    def parts_dl(self):
        if not hasattr(self, "_pdl"):
            f = PARTS_FILE.parent / ("weekly" if self.unit == "week" else "") / "realtime_parts_dl_mining.js"
            self._pdl = None
            if f.exists():
                R = load_js(f.name, f.parent)
                self._pdl = {"label": R["label"], "groups": R["groups"], "v": {g: arr(a) for g, a in R["v"].items()}}
        return self._pdl

    def rt_mean(self, mi, month):
        """Typical locality's real-time total of the REPLACED terms in a month (mean over localities with a row)."""
        key = ("rt_mean", mi)
        if key not in self._calc:
            C, dnc = self.models[mi]["contrib"], self.calc(mi)["dnc"]
            tot, n = np.zeros(self.P), np.zeros(self.P)
            for f in sorted((self.dir / "contrib").glob(f"{C['key']}_*.js")):
                t = f.read_text(encoding="utf-8")
                o = json.loads(t[t.index("(") + 1:t.rindex(")")])
                rep_ = [o["v"][t_] for t_ in C["terms"] if t_ in REPLACED and t_ in o["v"]]
                for q, (li, mo) in enumerate(zip(o["li"], o["month"])):
                    d = dnc[li * self.P + mo - 1]
                    if np.isnan(d):
                        continue
                    tot[mo - 1] += sum(r[q] for r in rep_) + d
                    n[mo - 1] += 1
            self._calc[key] = tot / np.maximum(n, 1)
        return self._calc[key][month - 1]

    def mining(self, i, month):
        """Mining within 2 km of locality i, as it stands when planning on the 10th of this month."""
        year = int(self.RT["year"])
        plan_day = f"{year}-{month:02d}-{RT_DAY:02d}"
        t = year * 12 + month
        past = [a for a in self.alerts.get(i, []) if 1 <= t - (a["year"] * 12 + a["month"]) <= 12
                and a["published"] <= plan_day]            # only clearings published by the planning day
        out = {"garimpo_ha_within_2km_on_%s_map" % self.garimpo_year: self.garimpo.get(i, 0),
               "clearings_published_by_10th_detected_past_12_months": [
                   {"detected": f"{MONTHS[a['month'] - 1]} {a['year']}", "published": a["published"],
                    "illegal_mining": a["illegal_mining"], "alerts": a["alerts"], "ha": a["ha"]} for a in past]}
        out["illegal_mining_clearings_past_12_months"] = sum(a["alerts"] for a in past if a["illegal_mining"])
        return out

    def nearby(self, locality, month, radius_km=10, n=10, state=None, model=None):
        mi, state = self.model_index(model), self.check(month, state)
        i = self.idx.get(str(locality).strip().upper())
        if i is None:
            raise ValueError(f"No locality '{locality}'. Localities are coded like L14288.")
        radius_km = max(0.5, min(float(radius_km), 50))
        dlat, dlon = self.latr - self.latr[i], self.lonr - self.lonr[i]
        h = np.sin(dlat / 2) ** 2 + np.cos(self.latr[i]) * np.cos(self.latr) * np.sin(dlon / 2) ** 2
        km = 2 * 6371.0 * np.arcsin(np.sqrt(h))
        near = [int(q) for q in np.argsort(km) if q != i and km[q] <= radius_km]
        e = self.calc(mi)["exp"][month - 1::self.P]
        ranks = {}
        for st in set(str(self.state[q]) for q in near + [i]):
            ranks.update({int(q): k + 1 for k, q in enumerate(self.order(mi, month, st))})
        def one(q):
            r = self.row(mi, q, month)
            r.update({"km_away": r2(km[q], 1), "rank_in_own_state": ranks.get(q), "mining_within_2km": self.mining(q, month)})
            return r
        near.sort(key=lambda q: -(e[q] if not np.isnan(e[q]) else -1))
        base = self.row(mi, i, month)
        base["rank_in_own_state"] = ranks.get(i)
        return {"model": self.labels[mi], "month": self.plabel(month), "from": base,
                "radius_km": radius_km, "localities_within_radius": len(near),
                "nearby_by_expected_cases": [one(q) for q in near[:max(1, min(int(n), 30))]]}

    @staticmethod
    def _find(o, i, month):
        if not o:
            return None
        ix = o.get("_ix")
        if ix is None:      # (locality, month) -> row, built once per (cached) contribution file
            ix = o["_ix"] = {(li, mo): q for q, (li, mo) in enumerate(zip(o["li"], o["month"]))}
        return ix.get((i, month))

    def find_municipality(self, name, month, model=None, n=10):
        mi = self.model_index(model)
        self.check(month, None)
        f = fold(name)
        codes = [c for c, nm in self.mun_name.items() if fold(nm) == f] or \
                [c for c, nm in self.mun_name.items() if f in fold(nm)]
        if not codes:
            raise ValueError(f"No municipality matching '{name}'.")
        if len(codes) > 5:
            return {"matches": sorted(self.mun_name[c] for c in codes)[:30], "note": "Too many matches; be more specific."}
        out = []
        for c in codes:
            st = self.state[self.mun == c]
            st = str(st[0]) if len(st) else None
            o = self.order(mi, month, st) if st else []
            ranked = [(k + 1, int(i)) for k, i in enumerate(o) if int(self.mun[i]) == c]
            out.append({"municipality": self.mun_name[c], "state": st, "localities": len(ranked),
                        "top": [self.row(mi, i, month, rank=k) for k, i in ranked[:max(1, min(int(n), 30))]],
                        "rank_is_within": st})
        return {"model": self.labels[mi], "month": self.plabel(month), "results": out}

    def model_scores(self):
        R = self.compare["modes"]["realtime"]
        out = {"what": "Hold-out year %s, planning on the 10th. For each budget (share of localities visited each month), "
                       "the share of the year's cases reached, with 95%% bootstrap intervals over %d municipalities."
                       % (self.compare["year"], R["municipalities"]),
               "rules": {}}
        for rule, v in R["share"].items():
            out["rules"][rule] = [{"budget_share": b, "cases_reached": r2(e, 3), "lo": r2(lo, 3), "hi": r2(hi, 3)}
                                  for b, e, lo, hi in zip(v["budget"], v["est"], v["lo"], v["hi"])]
        out["calibration_predicted_over_observed"] = {k.replace("pred_over_obs.", ""): {kk: r2(vv, 3) for kk, vv in v.items()}
                                                      for k, v in R.get("fit", {}).items()}
        out["note"] = "INLA rows are the INLA zinb2 + mining + neighbours run, Transformer rows the transformer + mining + neighbours run."
        return out

    def state_delays_realtime(self, state=None):
        """What was known about reporting delays when planning: the share of a month's cases entered by the 10th of
        the next month, learnt from the previous year (the nowcast's completeness)."""
        sh = self.RT.get("entered_share") or {}
        if state:
            hit = [k for k in sh if fold(k) == fold(state)]
            if not hit:
                raise ValueError(f"No delay data for '{state}'.")
            sh = {hit[0]: sh[hit[0]]}
        u = self.unit
        return {"what": f"Share of a {u}'s cases entered in SIVEP-Malaria by the planning day ({self.plan_day}), learnt from "
                        f"{self.RT.get('completeness_from')} (what the nowcast uses). Lower = more of last {u}'s cases "
                        f"still to come, so last {u}'s count as entered is more of an undercount.",
                "entered_share_by_planning_day": sh}

    def state_delays(self, state=None):
        rows = self.delays["states"]
        if state:
            rows = [r for r in rows if fold(r["name"]) == fold(state) or fold(r["abbr"]) == fold(state)]
            if not rows:
                raise ValueError(f"No delay data for '{state}'.")
        keep = ("abbr", "name", "cases", "median", "p90", "in_day10", "in_next_month")
        return {"what": "Days from notification to entry in SIVEP-Malaria (%s). in_day10 = share of a month's cases entered "
                        "by the 10th of the next month." % ", ".join(map(str, sorted(set(self.delays["years"])))),
                "all_states": {k: self.delays["all"][k] for k in keep[2:] if k in self.delays["all"]},
                "states": [{k: r.get(k) for k in keep} for r in rows],
                "entered_share_by_10th_used_by_nowcast": self.RT.get("entered_share")}

    # ---------- for the page ----------
    def targets(self, month, state=None, budget=100, model=None):
        mi, state = self.model_index(model), self.check(month, state)
        o = self.order(mi, month, state)[:max(1, min(int(budget), 2000))]
        e = self.calc(mi)["exp"][month - 1::self.P]
        return [{"rank": k + 1, "locality": self.ids[i], "lat": self.lat[i], "lon": self.lon[i],
                 "expected": r2(e[i]), "municipality": self.mun_name.get(int(self.mun[i]), "")} for k, i in enumerate(o)]

    def all_points(self, month, state=None, model=None):
        """Every locality for the map: rank within the scope (null outside it or with no prediction) and expected cases."""
        mi, state = self.model_index(model), self.check(month, state)
        e = self.calc(mi)["exp"][month - 1::self.P]
        rank = [None] * self.N
        for k, q in enumerate(self.order(mi, month, state)):
            rank[int(q)] = k + 1
        return {"exp": [r2(x) for x in e], "rank": rank}

    def locs(self):
        return {"id": self.ids, "lat": self.lat, "lon": self.lon, "state": self.state.tolist(),
                "mun": [self.mun_name.get(int(c), "") for c in self.mun], "code": [int(c) for c in self.mun]}

    def mining_layer(self, month):
        year = int(self.RT["year"])
        t, plan_day = year * 12 + month, f"{year}-{month:02d}-{RT_DAY:02d}"
        ill = {}
        for i, al in self.alerts.items():
            n = sum(a["alerts"] for a in al if a["illegal_mining"] and 1 <= t - (a["year"] * 12 + a["month"]) <= 12
                    and a["published"] <= plan_day)
            if n:
                ill[i] = n
        return {"illegal_past_12": [{"i": i, "n": n} for i, n in ill.items()],
                "garimpo": [{"i": i, "ha": ha} for i, ha in self.garimpo.items() if ha > 0], "map_year": self.garimpo_year}

    def points(self, ids):
        return [{"locality": k, "lat": self.lat[self.idx[k]], "lon": self.lon[self.idx[k]]} for k in ids if k in self.idx]
