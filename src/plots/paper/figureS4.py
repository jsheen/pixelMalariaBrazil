"""Figure S4: seasonality and nearby cases. A: each state's seasonal profile; B: peak month by municipality; C: onsets by the
cases nearby.
    python3 src/plots/paper/figureS4.py
A, B: monthly cases 2003-2024 (as Figure 1). Every year counts equally: a month's cases are divided by that year's monthly mean, so
epidemic years do not dominate. B: timing of the first annual harmonic of that profile; municipalities with at least
MIN_CASES cases, and only if the seasonal swing is at least MIN_AMP of the mean.
C: share of localities with an onset (first case after at least 3 case-free months), by last month's cases within 10 km.
"""
from common import *  # noqa: F401,F403
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from cases_matrix import legal_amazon_gpkg, load
from figure1 import STATES, letter, onsets_within
from spread_maps import PROJ
import geopandas as gpd
from matplotlib.patheffects import withStroke

MIN_CASES, MIN_AMP = 500, 0.10
MON = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]
d = load()
C, yr, mo = d["C"].astype(float), d["year"], d["month"]


def profile(cases):
    """Mean over years of (month's cases / the year's monthly mean); cases: one value per month of the series."""
    q = pd.DataFrame({"y": yr, "m": mo, "c": cases}).pivot(index="y", columns="m", values="c")
    q = q[q.sum(1) >= 12]                                               # years with very few cases say nothing about timing
    return q.div(q.mean(1), axis=0)


# A: states
st = pd.Series(d["state"]).replace({"Amazônas": "Amazonas"}).to_numpy()
tot = pd.Series({s: C[st == s].sum() for s in np.unique(st)}).sort_values(ascending=False)
tot = tot[tot >= 1000]
P = {"All": profile(C.sum(0)), **{s: profile(C[st == s].sum(0)) for s in tot.index}}
Z = pd.DataFrame({s: p.mean() for s, p in P.items()}).T
print(Z.round(2).to_string()); print("peak month:", Z.idxmax(axis=1).to_dict(), "\nyears used:", {s: len(p) for s, p in P.items()})
print("years in which the state's peak month was within 1 month of its usual one:",
      {s: f"{np.mean([min(abs(k - Z.loc[s].idxmax()), 12 - abs(k - Z.loc[s].idxmax())) <= 1 for k in p.idxmax(axis=1)]):.0%}" for s, p in P.items()})

# B: municipalities
code = pd.Series(d["ids"]).str[:6].to_numpy()
rows = []
for c in np.unique(code):
    x = C[code == c].sum(0)
    if x.sum() < MIN_CASES:
        continue
    p = profile(x).mean().to_numpy()
    h = (p * np.exp(-2j * np.pi * (np.arange(12)) / 12)).sum() / 6         # p ~ 1 + |h| cos(2 pi (m - phase) / 12)
    rows.append((c, x.sum(), abs(h), (-np.angle(h) * 12 / (2 * np.pi)) % 12))
M = pd.DataFrame(rows, columns=["code", "cases", "amp", "phase"])
M["peak"] = np.round(M.phase).astype(int) % 12                             # 0 = January
M["clear"] = M.amp >= MIN_AMP
print(f"{len(M)} municipalities with >= {MIN_CASES} cases ({M.cases.sum() / C.sum():.1%} of cases); {M.clear.sum()} with a clear season; median swing {M.amp.median():.2f}")
print("municipalities by peak month (Jan-Dec):", M[M.clear].peak.value_counts().reindex(range(12), fill_value=0).tolist())
M.to_csv(OUT / "figureS4_peak_month.csv", index=False)

TOP, LOW = 88, 45                                                       # heights (mm) of the two rows
fig = plt.figure(figsize=(180 * MM, (TOP + LOW) * MM))
up = lambda y: (y * TOP + LOW) / (TOP + LOW)  # noqa: E731               # position within the upper row
box = lambda x, y, w, h: fig.add_axes([x, up(y), w, h * TOP / (TOP + LOW)])  # noqa: E731
ax = box(0.105, 0.24, 0.315, 0.68)
v = np.abs(np.log2(Z)).to_numpy().max()
im = ax.imshow(np.log2(Z), cmap="BrBG", vmin=-1, vmax=1, aspect="auto")
ax.set_xticks(range(12), MON); ax.set_yticks(range(len(Z)), Z.index); ax.tick_params(length=0); ax.grid(False)
for i, s in enumerate(Z.index):
    ax.scatter(Z.loc[s].to_numpy().argmax(), i, s=14, color="white", ec=TEXT, lw=0.6)
ax.axhline(0.5, color="white", lw=2.5)
for q in ax.spines.values():
    q.set_visible(False)
cax = box(0.155, 0.12, 0.215, 0.024)
cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="both" if v > 1 else "neither"); cb.outline.set_visible(False)
cb.set_ticks([-1, 0, 1]); cb.set_ticklabels(["½×", "average", "2×"]); cax.tick_params(length=2)
cax.set_xlabel("Cases relative to the year's average month", fontsize=7.2, labelpad=2)
letter(ax, "a", x=-52)

ax = box(0.45, 0.13, 0.545, 0.79)
states, muns = (g.to_crs(PROJ) for g in legal_amazon_gpkg())
key = next(c for c in muns.columns if muns[c].astype(str).str.replace(r"\.0$", "", regex=True).str[:6].isin(M.code).sum() > 0.9 * len(M))
muns["code"] = muns[key].astype(str).str.replace(r"\.0$", "", regex=True).str[:6]
g = muns.merge(M, on="code", how="left")
print("municipalities not on the map:", len(set(M.code) - set(muns.code)))
wheel = ListedColormap(["#3b5ba9", "#5a86c5", "#6fb3b8", "#5fa777", "#8fbf5a", "#cfd35a", "#f2c14e", "#ee9640", "#dd6b3d", "#c4454d", "#a03a72", "#6a4595"])
g[g.peak.isna()].plot(ax=ax, color="#f6f6f6", ec="#dddddd", lw=0.2)
g[g.clear == False].plot(ax=ax, color="#c9c9c9", ec="white", lw=0.2)  # noqa: E712
k = g[g.clear == True]  # noqa: E712
k.plot(ax=ax, color=[wheel(int(q)) for q in k.peak], ec="white", lw=0.2)
states.boundary.plot(ax=ax, color="#555", lw=0.6)
for ab, ll in STATES.items():
    q = gpd.GeoSeries(gpd.points_from_xy([ll[0]], [ll[1]]), crs=4326).to_crs(PROJ).iloc[0]
    ax.text(q.x, q.y, ab, ha="center", va="center", fontsize=8, weight="bold", color="#222",
            path_effects=[withStroke(linewidth=w, foreground="white", alpha=0.22) for w in np.arange(7, 1, -1)])
ax.set_axis_off(); ax.set_anchor("N")
lx = box(0.50, 0.095, 0.30, 0.03); lx.imshow(np.arange(12)[None], cmap=wheel, aspect="auto"); lx.set_xticks(range(12), MON); lx.set_yticks([]); lx.grid(False)
lx.tick_params(length=0); lx.set_title("Peak month", fontsize=7.5, loc="left", pad=3)
for q in lx.spines.values():
    q.set_visible(False)
for i, (c, t) in enumerate((("#c9c9c9", "No clear season"), ("#f6f6f6", f"Under {MIN_CASES} cases"))):
    y0 = 0.112 - 0.045 * i
    fig.patches.append(plt.Rectangle((0.83, up(y0)), 0.018, 0.026 * TOP / (TOP + LOW), transform=fig.transFigure, fc=c, ec="#bbb", lw=0.4)); fig.text(0.854, up(y0 + 0.012), t, fontsize=7, va="center")
letter(ax, "b", x=2)

# C: onsets by the cases nearby last month
o = onsets_within(10); v = 100 * o["mean"].to_numpy(); at = -np.arange(len(o))
ax = fig.add_axes([0.105, 11 / (TOP + LOW), 0.87, 27 / (TOP + LOW)])
ax.barh(at, v, color="#56607a", height=0.7)
for y, q in zip(at, v):
    ax.text(q + 0.05, y, f"{q:.1f}%", va="center", fontsize=7.5)
ax.set_yticks(at, o.index); ax.grid(axis="y", visible=False); ax.set_xlim(0, 1.08 * v.max())
ax.set_ylabel("Cases within 10 km\nlast month"); ax.set_xlabel("Localities with onset (%)")
letter(ax, "c", x=-52)
save(fig, "Figs/Supplementary", "FigureS4")
