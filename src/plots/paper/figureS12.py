"""Figure S12: limits of the data. Which cases the studied localities cover (A), how large the localities are (B, C) and how much smaller than their
municipality (D, E); how late cases reach the surveillance system (F) and satellite alerts of clearing are published (G).
    python3 src/plots/paper/figureS12.py
A-E: totals behind the private page's Coverage and Compare tabs (app/data/coverage.js, areas.js) and outline_areas.R's results/paper/outline_areas.csv.
F: SIVEP-Malaria notifications of 2024 in the 15,221 localities (positive exams, no cure-verification slides, probable locality of infection);
delay = date entered (DT_DIGIT) - date notified (DT_NOTIF), as app/weekly/prepare_delay_weekly.R. Only summaries are written.
G: MapBiomas Alerta, the private page's Delays tab (app/data/data_delays.js, made by app/prepare_data_delays.py).
"""
import json

import numpy as np
import pandas as pd

import forecast_performance as P
from cases_matrix import SEC, load
from common import *  # noqa: F401,F403

js = lambda f: json.loads((ROOT / "app/data" / f"{f}.js").read_text().split("=", 1)[1].strip().rstrip(";"))  # noqa: E731
C, AR = js("coverage"), js("areas"); CIRCLE = AR["circle_km2"]
IN, OUT_, REST, MUN = "#2a8c82", "#dca54c", "#cfcfcf", "#7b5ea7"
FS, W, H, LOW = 9, 180, 217, 69                                           # LOW: height of the bottom row (delays)
fig = plt.figure(figsize=(W * MM, H * MM))
box = lambda x, y, w, h: fig.add_axes([x / W, (y + LOW) / H, w / W, h / H])  # noqa: E731
A, B, Cc, D, E = box(24, 90, 36, 50), box(84, 90, 38, 50), box(140, 90, 38, 50), box(14, 12, 72, 50), box(104, 12, 70, 50)

# A: share of 2024 cases by whether the locality is studied
st = sorted((s for s in C["states"] if s["cases"] >= 500), key=lambda s: s["name"])
cat = {c["cat"]: c["cases"] for c in C["cats"]}
rows = [(s["name"], s["app"], s["no_coords"], s["cases"]) for s in st] + [("All", cat["app"], cat["no_coords"], C["total"])]
for i, (nme, a, b, t) in enumerate(rows):
    y = -i - (0.35 if nme == "All" else 0); left = 0
    for v, c in ((a, IN), (b, OUT_), (t - a - b, REST)):
        A.barh(y, 100 * v / t, 0.72, left=left, color=c, lw=0); left += 100 * v / t
    A.text(3, y, f"{100 * a / t:.0f}", va="center", color="white", fontsize=FS - 1)
    print(nme, t, round(100 * a / t, 1), round(100 * b / t, 1))
A.set_yticks([-i - (0.35 if r[0] == "All" else 0) for i, r in enumerate(rows)], [r[0] for r in rows]); A.tick_params(axis="y", length=0)
A.set_xlim(0, 100); A.set_xticks((0, 50, 100)); A.grid(axis="y", visible=False); A.set_xlabel("Cases, 2024 (%)", fontsize=FS)

# B, C: inhabitants and buildings per locality
for ax, k, lab in ((B, "inh", "Inhabitants"), (Cc, "bld", "Buildings")):
    z = C["size"][k]; n = len(z["bins"])
    for j, (g, c) in enumerate((("app", IN), ("no_coords", OUT_))):
        v = np.array(z[g]["localities"], float); ax.barh(-np.arange(n) + (0.2 - 0.4 * j), 100 * v / v.sum(), 0.4, color=c, lw=0)
        print(lab, g, int(v.sum()), "median", z[g]["median"], "10-90%", z[g]["q10"], z[g]["q90"])
    ax.set_yticks(-np.arange(n), [b.replace("0 / not recorded", "0 or missing") for b in z["bins"]]); ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False); ax.set_xlim(0, 26); ax.set_xticks((0, 10, 20)); ax.set_xlabel("Localities (%)", fontsize=FS); ax.set_title(lab, fontsize=FS, color="#444", pad=3)

# D, E: area of the outlined localities and of their municipalities
ids = [str(i) for i in P.weekly_2024()[1]]; mun = pd.Series({i: AR["mun"][i[:6]] for i in ids})
o = pd.read_csv(OUT / "outline_areas.csv", dtype={"unique_id": str}).set_index("unique_id").outline_km2; o = o[o.index.isin(mun.index)]; m = mun[o.index]
assert len(o) == C["outlines"]["app"]["localities"] and abs(o.median() - C["outlines"]["app"]["median"]) < 1e-6


def hist(ax, v, lo, hi, c, lab):
    e = np.arange(lo, hi + 0.01, 0.25); x = np.log10(np.asarray(v)); print(lab, len(x), "median", 10 ** np.median(x), "10-90%", 10 ** np.percentile(x, [10, 90]), "outside axis", ((x < lo) | (x > hi)).sum())
    h = 100 * np.histogram(x, e)[0] / len(x); ax.stairs(h, e, color=c, fill=True, alpha=0.35, lw=0); ax.stairs(h, e, color=c, lw=1.3, label=lab)


hist(D, o, -3, 5.5, IN, "Outlined locality"); hist(D, m, -3, 5.5, MUN, "Its municipality")
D.axvline(np.log10(CIRCLE), color="black", lw=1.2, ls="--", label="2 km circle")
hist(E, m / o, 0, 8, IN, "Outlined locality"); hist(E, mun / CIRCLE, 0, 8, "#555555", "2 km circle")
# E is spaced by log10(municipality / locality) and labelled as the reduction, 100 x (1 - locality / municipality)
num = lambda v: f"{v:,.0f}" if v >= 1 else f"{v:g}"  # noqa: E731
for ax, t, lab in ((D, (0.001, 0.1, 10, 1000, 100000), "Area (km²)"), (E, (1, 10, 100, 1000, 10000, 1000000), "Reduction in area from municipality (%)")):
    ax.set_xticks(np.log10(t), [num(v) for v in t] if ax is D else ["0", "90", "99", "99.9", "99.99", "99.9999"]); ax.set_xlabel(lab, fontsize=FS); ax.set_ylabel("Localities (%)", fontsize=FS); ax.set_ylim(0, None)
    ax.legend(loc="upper left" if ax is D else "upper right", fontsize=FS - 1, frameon=False, handlelength=1.2, labelspacing=0.3, borderaxespad=0.1)
D.set_xlim(-3, 5.5); E.set_xlim(0, 8.3)
for ax in (A, B, Cc, D, E):
    ax.tick_params(labelsize=FS - 1); ax.set_axisbelow(True)
fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in (IN, OUT_, REST)], ["Studied localities", "Registered, no coordinates", "Other or unknown (A only)"], loc="center", bbox_to_anchor=(0.5, (75.5 + LOW) / H), ncol=3,
           fontsize=FS, frameon=False, handlelength=1, handleheight=1, columnspacing=1.6)

# F, G: delays
DAYS = 60
UF = {"12": "Acre", "16": "Amapá", "13": "Amazonas", "51": "Mato Grosso", "15": "Pará", "11": "Rondônia", "14": "Roraima", "21": "Maranhão", "17": "Tocantins"}
HUE = {"Mato Grosso": "#b8860b", "Acre": "#2e7d32", "Amapá": "#d45087", "Amazonas": "#5e3c99", "Rondônia": "#17a2a2", "Pará": "#8c510a", "Roraima": "#c1121f"}
f = next((SEC / "sivep").glob("NOTI24_SIVEP.csv*"))
s = pd.read_csv(f, sep=";", dtype=str, encoding="latin-1", usecols=lambda c: c.strip() in ("DT_NOTIF", "DT_DIGIT", "MUN_INFE", "LOC_INFE", "RES_EXAM", "ID_LVC")).rename(columns=str.strip)
s = s[(s.RES_EXAM.fillna("") != "1") & (s.ID_LVC.fillna("").str.strip() != "1") & s.MUN_INFE.notna() & s.LOC_INFE.notna()]
s["id"] = s.MUN_INFE.str.strip() + "_" + pd.to_numeric(s.LOC_INFE, errors="coerce").astype("Int64").astype(str)
s = s[s.id.isin(set(pd.Index(load()["ids"].astype(str))))]
n, e = (pd.to_datetime(s[c], format="%d/%m/%Y", errors="coerce") for c in ("DT_NOTIF", "DT_DIGIT"))
print(f"{len(s):,} cases; dates missing {(n.isna() | e.isna()).mean():.2%}, entered before notified {(e < n).mean():.2%}")
s["state"], s["delay"] = s.MUN_INFE.str[:2].map(UF), (e - n).dt.days
sunday = n - pd.to_timedelta((n.dt.dayofweek + 1) % 7, unit="D")
s["by_monday"] = (e - sunday).dt.days <= 8                                       # entered by the Monday on which the next week is planned
s = s[s.delay >= 0]
cum = lambda d: np.array([(d.delay <= k).mean() for k in range(DAYS + 1)]) * 100  # noqa: E731
rows = {"All": s, **{u: s[s.state == u] for u in HUE}}
tab = pd.DataFrame({u: dict(cases=len(d), median=d.delay.median(), p90=d.delay.quantile(.9), day7=cum(d)[7], day30=cum(d)[30], by_monday=100 * d.by_monday.mean()) for u, d in rows.items()}).T
print(tab.round(1).to_string()); tab.to_csv(OUT / "figureS12_delays.csv")

F, G = box(14, 12 - LOW, 72, 48), box(104, 12 - LOW, 70, 48)
for u in sorted(HUE):
    F.plot(range(DAYS + 1), cum(rows[u]), color=HUE[u], lw=1.5, label=u)
F.plot(range(DAYS + 1), cum(s), color="black", lw=2.4, label="All")
F.set_xlim(0, DAYS); F.set_ylim(0, 100); F.set_xticks(range(0, DAYS + 1, 10)); F.set_xlabel("Days since notification", fontsize=FS); F.set_ylabel("Cases entered (%)", fontsize=FS)
F.legend(loc="lower right", fontsize=FS - 1, handlelength=1.4, labelspacing=0.25, borderaxespad=0.3, frameon=True, framealpha=1, edgecolor="none")

X = json.loads((ROOT / "app/data/data_delays.js").read_text().split("=", 1)[1].strip().rstrip(";"))
for k, c, lab in (("deforestation", "#33691e", "Deforestation"), ("mining", "#6d4c41", "Illegal mining")):
    v = 100 * np.array(X[k]["pooled"]); G.plot(X["k"], v, color=c, lw=2, label=lab); print(lab, dict(zip(X["k"], v.round(0))))
G.set_xlim(1, 24); G.set_ylim(0, 100); G.set_xticks((1, 6, 12, 18, 24)); G.set_xlabel("Months since the month of detection", fontsize=FS); G.set_ylabel("Cleared area published (%)", fontsize=FS)
G.legend(loc="lower right", fontsize=FS - 1, handlelength=1.4, labelspacing=0.25, borderaxespad=0.3, frameon=True, framealpha=1, edgecolor="none")
for ax in (F, G):
    ax.tick_params(labelsize=FS - 1)
for a, x, y in (("A", 1, 142), ("B", 64, 142), ("C", 123, 142), ("D", 1, 64), ("E", 92, 64), ("F", 1, -5), ("G", 92, -5)):
    fig.text(x / W, (y + LOW) / H, a, fontsize=14, weight="bold", va="bottom")
save(fig, "Figs/Supplementary", "FigureS12")
