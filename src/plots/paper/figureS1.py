"""Figure S1: from data to evaluation, in pictures. Counts traced on 24 December 2026.   python3 src/plots/paper/figureS1.py
Real data: weekly cases of all localities (2004-2024); the 15,221 localities, coloured by their rank for each covariate (mean of 2023-2024). The ranking at the
bottom is made up. 16,002 geolocated localities (shapefile/locs_sf) - 750 coordinate errors (dropped_localities_coords.csv) - 28 absent from
twokm_weekly/merged.csv.gz - 1 in Ceara - 2 without protected-area data = 15,221. Cases: locality_case_weekly.csv (all) and merged.csv.gz (localities kept).
"""
import geopandas as gpd
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from common import *  # noqa: F401,F403
MINI, STATES = OUT / "figureS1_maps.npz", OUT / "figureS1_states.gpkg"                 # cache of the pictures' data (local); delete to rebuild


def cache():
    import json
    import pandas as pd
    from cases_matrix import SEC, legal_amazon_gpkg, load
    from spread_maps import PROJ
    d, p = load(), np.load(SEC / "dl/panel_train2023_mining_nb10.npz", allow_pickle=True)
    f = json.loads((SEC / "dl/panel_train2023_mining_nb10.json").read_text())["features"]
    i = pd.Index(p["ids"].astype(str)).get_indexer(d["ids"].astype(str)); assert (i >= 0).all()
    q = gpd.GeoSeries(gpd.points_from_xy(d["lon"], d["lat"]), crs=4326).to_crs(PROJ)
    w = pd.read_csv(SEC / "twokm_weekly/locality_case_weekly.csv", usecols=["year", "week", "cases"]).groupby(["year", "week"]).cases.sum()
    np.savez(MINI, x=q.x, y=q.y, wk=w.to_numpy(), feat=np.array(f), X=p["X"][:, -24:].mean(1)[i])
    s = legal_amazon_gpkg()[0].to_crs(PROJ); s["geometry"] = s.simplify(3000); s.to_file(STATES)


if not (MINI.exists() and STATES.exists()):
    cache()
z, st = np.load(MINI), gpd.read_file(STATES); feat = list(z["feat"])
W, H = 180, 207
RED, SLATE, GREEN, DARK, SOFT, LINE, VAL = "#b5123e", "#5b6b7a", "#1b7f5c", "#2b2b2b", "#666666", "#b5b5b5", "#f2b134"
fig = plt.figure(figsize=(W * MM, H * MM)); ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, W), ylim=(0, H)); ax.axis("off")
tint = lambda c, k: tuple(1 - k * (1 - v) for v in to_rgb(c))  # noqa: E731
sub = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])  # noqa: E731


def card(x, y, w, h, head, c):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=2", fc="white", ec="#d9d9d9", lw=0.9))
    write(x + 3, y + h - 4.8, head, fontsize=9.6, weight="bold", color=c)


def write(x, y, t, **k):
    return ax.text(x, y, t, **{"fontsize": 8, "va": "center", "ha": "left", "color": DARK, "linespacing": 1.3, **k})


def flow(a, b, c=LINE, rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>,head_width=2,head_length=3.2", connectionstyle=f"arc3,rad={rad}", lw=1.8, color=c, shrinkA=0, shrinkB=0))


def dots(a, v=None, c=SLATE, s=0.35):
    a.axis("off"); a.set_aspect("equal"); st.plot(ax=a, color="#f6f6f6", ec="#c4c4c4", lw=0.35)
    if v is None:
        a.scatter(z["x"], z["y"], s=s, color=c, lw=0, rasterized=True)
    else:
        r = np.argsort(np.argsort(v)) / len(v) if len(np.unique(v)) > len(v) / 2 else np.where(v > v.min(), 0.35 + 0.65 * np.argsort(np.argsort(v)) / len(v), 0)
        o = np.argsort(r); a.scatter(z["x"][o], z["y"][o], s=s, c=r[o], cmap=LinearSegmentedColormap.from_list("m", ["#dfe5e2", tint(c, 0.55), c]), lw=0, rasterized=True)
    a.set_aspect("equal")


# 1 sources
y, h = 147, 58
card(2, y, 52, h, "Malaria cases", RED); a = sub(7, y + 23.5, 42, 25); v = z["wk"]; t = 2004 + np.arange(len(v)) / 52.18
a.fill_between(t, v, color=tint(RED, 0.25), lw=0); a.plot(t, v, color=RED, lw=0.7); a.set(xlim=(2004, 2025), ylim=(0, None), yticks=[]); a.set_xticks((2004, 2014, 2024)); a.tick_params(labelsize=7.5, length=0); a.grid(False); a.spines["left"].set_visible(False); a.spines["bottom"].set_color("#bbbbbb")
write(5, y + 15, "5.18 million", fontsize=13, weight="bold", color=RED); write(5, y + 6.6, "notifications, 2004–2024\nSIVEP-Malaria, positive tests\nonly, no cure checks", color=SOFT, fontsize=7.6)
card(57, y, 52, h, "Localities", SLATE); dots(sub(58, y + 18.5, 50, 32)); write(60, y + 15, "15,221", fontsize=13, weight="bold", color=SLATE); write(60, y + 6.6, "of 16,002 with coordinates\n−750 coordinate errors\n−31 other exclusions", color=SOFT, fontsize=7.6)
card(112, y, 66, h, "Environment and people", GREEN)
for i, (lab, f, c) in enumerate((("Forest", "forest_area_prop", "#1b7f5c"), ("Mining", "mine_map_w25", "#8a5a14"), ("Rainfall", "precip_mm_monthly_total_lag1", "#2166ac"), ("Population", "population", "#6a3d9a"))):
    xx, yy = 113.5 + 32 * (i % 2), y + 31.5 - 20.5 * (i // 2); dots(sub(xx + 4.5, yy - 0.7, 29, 16.6), z["X"][:, feat.index(f)], c, 0.2); write(xx + 1, yy + 1.4, lab, fontsize=7.6, color=c, weight="bold"); write(xx + 1, yy - 1.7, ("MapBiomas", "MapBiomas", "ERA5-Land", "LandScan")[i], fontsize=7, color=SOFT)
write(114.5, y + 4, "Also deforestation (MapBiomas), temperature\n(ERA5-Land), El Niño (NOAA), roads, protected areas", fontsize=7, color=SOFT)

# 2 dataset
y1, y, h = y, 116, 19
for x, c, r in ((28, RED, 0), (83, SLATE, 0), (145, GREEN, 0)):
    flow((x, y1 - 0.6), (x, y + h + 0.6), c)
write(30.5, 141, "Count per locality\nand week", color=SOFT, fontsize=7.4); write(85.5, 141, "Match cases to place\nof infection", color=SOFT, fontsize=7.4); write(147.5, 141, "Measure within 2 km\n(mining to 50 km),\nlag 1–2 weeks", color=SOFT, fontsize=7.4)
ax.add_patch(FancyBboxPatch((2, y), 176, h, boxstyle="round,pad=0,rounding_size=2", fc=DARK, ec="none"))
write(5, y + 5, "Plus each locality's own recent cases, and cases in other localities within 10 km", color="#dddddd", fontsize=8)
write(5, y + 12.4, "Weekly dataset", fontsize=10.5, weight="bold", color="white")
for x, n, u in ((52, "15,221", "localities"), (94, "1,095", "weeks"), (128, "3.50 million", "cases")):
    e = write(x, y + 12.4, n, fontsize=14, weight="bold", color="white"); fig.canvas.draw(); q = e.get_window_extent().transformed(ax.transData.inverted()); write(q.x1 + 1.5, y + 12, u, color="#dddddd", fontsize=8.6)

# 3 models
y1, y, h = y, 78, 32
for x in (30, 90, 150):
    flow((x, y1 - 0.6), (x, y + h + 0.6))
card(2, y, 56, h, "INLA", BLUE); write(5, y + 7, "Bayesian spatial model (BYM2);\ntype 2 zero-inflated negative\nbinomial (not a hurdle)", fontsize=7.8, color=SOFT)
P = np.array([(28, 14), (34, 18.5), (41, 15), (47, 19.5), (52, 14), (36, 12), (46, 12)]) + [2, y + 4]
for i, j in ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 2), (2, 6), (6, 4), (1, 5), (3, 6)):
    ax.plot(*P[[i, j]].T, color=tint(BLUE, 0.5), lw=1.1)
ax.scatter(*P.T, s=[40, 22, 60, 30, 48, 18, 26], color=BLUE, zorder=3)
card(62, y, 56, h, "Transformer", ORANGE); write(65, y + 7, "Deep learning on each locality's\npast 104 weeks; hurdle negative\nbinomial (Figure S2)", fontsize=7.8, color=SOFT)
for k in range(3):
    for i in range(6):
        for j in range(6):
            if k < 2:
                ax.plot([92 + 4 * i, 92 + 4 * j], [y + 25 - 4.5 * k, y + 20.5 - 4.5 * k], color=tint(ORANGE, 0.45), lw=0.35)
    ax.scatter(92 + 4 * np.arange(6), [y + 25 - 4.5 * k] * 6, s=13, color=ORANGE, zorder=3)
card(122, y, 56, h, "Baselines", GREY)
for i, (lab, n) in enumerate((("Last week's cases", 0.35), ("Last year's cases", 0.65), ("Logistic regression", 0.85))):
    ax.scatter([126.5], [y + 21 - 5 * i], s=16, color=GREY); write(129.5, y + 21 - 5 * i, lab)

write(129.5, y + 5.4, "(own cases, past 52 weeks; within\n10 km, past 4 weeks)", fontsize=7, color=SOFT)

# 4 training and testing
y1, y, h = y, 35, 37
for x in (30, 90, 150):
    flow((x, y1 - 0.6), (x, y + h + 0.6))
card(2, y, 176, h, "Training and testing", DARK)
X0, YW = 50, 6; at = lambda q: X0 + (q - 2004) * YW  # noqa: E731
for q in (2004, 2008, 2012, 2016, 2020, 2024):
    write(at(q) + 3, y + h - 4.5, str(q), ha="center", color=SOFT, weight="bold" if q == 2024 else "normal")
for i, (lab, c, f, a0, z0, val) in enumerate((("INLA", BLUE, 2004, 2005, 2023, 0), ("Transformer, validate", ORANGE, 2004, 2006, 2022, 1), ("Transformer, refit", ORANGE, 2004, 2006, 2023, 0), ("Logistic regression", GREY, 2022, 2023, 2023, 0))):
    yy = y + h - 12.2 - 5.4 * i; write(5, yy + 1.9, lab, color=c, weight="bold")
    seg = lambda p, q, fc: ax.add_patch(Rectangle((at(p) + 0.15, yy), (q - p + 1) * YW - 0.3, 3.8, fc=fc, ec="none"))  # noqa: E731
    seg(f, a0 - 1, tint(c, 0.25)); seg(a0, z0, c); seg(2023, 2023, VAL) if val else seg(2024, 2024, DARK)
for x, lab, fc in ((50, "Inputs only", "#d5d5d5"), (77, "Training", None), (101, "Validation", VAL), (128, "Test", DARK)):
    for n, c in enumerate((BLUE, ORANGE, GREY) if fc is None else (fc,)):
        w = 4 if fc else 4 / 3; ax.add_patch(Rectangle((x + n * w, y + 2), w, 2.6, fc=c, ec="none"))
    write(x + 5.2, y + 3.3, lab, fontsize=7.8)

# 5 evaluation
y1, y, h = y, 2, 27
flow((90, y1 - 0.6), (90, y + h + 0.6))
card(2, y, 176, h, "Rank localities every week of 2024", DARK)
for q, a, b in ((14.6, "Inputs", "Final case counts, and only the\ndata available at the time"), (5.4, "Scores", "Cases reached by visiting the top,\nprecision–recall, AUC, probabilities")):
    write(5, y + q + 1.6, a, weight="bold", fontsize=7.8); write(18, y + q, b, color=SOFT, fontsize=7.8)
v = 20 * np.exp(-np.arange(44) / 11); ax.bar(84 + 2 * np.arange(44), v, 1.4, bottom=y + 3, color=[ORANGE if i < 9 else "#cfcfcf" for i in range(44)], lw=0)
ax.plot([101.1] * 2, [y + 2, y + 24], color=DARK, lw=1, ls="--"); write(103, y + 21.6, "Top-ranked are visited", fontsize=8, weight="bold", color=ORANGE)
save(fig, "Figs/Supplementary", "FigureS1")
