"""Figure S11: the transformer's visit plans in 2024 (rankings as in Figure 3): cases reached every week (A), one week on the map (B).
    python3 src/plots/paper/figureS11.py
"""
import geopandas as gpd
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle
from matplotlib.patheffects import withStroke

from common import *  # noqa: F401,F403
from cases_matrix import legal_amazon_gpkg, load as load_localities
from figure1 import PROJ, STATES
from figure3 import FS, SEC, Y, at, got, n, rules, tie

W, H = 180, 146
fig = plt.figure(figsize=(W * MM, H * MM))
C = fig.add_axes([15 / W, 99 / H, 162 / W, 38 / H])
# panel A: cases reached week by week
wk, tot, f5, f1 = np.arange(1, 53), Y.sum(0), got["Transformer"][:at(5)].sum(0), got["Transformer"][:at(1)].sum(0)
C.fill_between(wk, 0, tot, color="#dcdcdc", lw=0); C.fill_between(wk, 0, f5, color="#f9b48f", lw=0); C.fill_between(wk, 0, f1, color=ORANGE, lw=0)
C.plot(wk, tot, color="black", lw=1.2)
C.set_xlim(1, 52); C.set_ylim(0, tot.max() * 1.22); C.set_xticks([1, 13, 26, 39, 52]); C.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
C.set_xlabel("Week of 2024", fontsize=FS); C.set_ylabel("Weekly cases", fontsize=FS)
lo = lambda v: v[16:50].min()  # noqa: E731
C.text(2, tot.max() * 1.11, "All cases", fontsize=FS, va="center")
C.text(33.5, (lo(f5) + f1[16:50].max()) / 2, f"Cases reached in the transformer's top {at(5)} localities (5%)", fontsize=FS, ha="center", va="center")
C.text(33.5, lo(f1) / 2, f"Cases reached in the transformer's top {at(1)} localities (1%)", fontsize=FS, ha="center", va="center")

C.tick_params(labelsize=FS - 0.4); C.set_axisbelow(True)
for a, y in (("A", 138), ("B", 82)):
    fig.text(1 / W, y / H, a, fontsize=14, weight="bold", va="bottom")

# the visits of one week, the one whose share of cases reached is closest to the median of the 52 weeks
size, s = at(5), rules["Transformer"]
share = got["Transformer"][:size].sum(0) / Y.sum(0)
print("share reached by week, top 5%: min, median, max", np.quantile(share, (0, .5, 1)).round(3))                 # quoted in the text
j = int(np.argmin(np.abs(share - np.median(share))))
chosen = np.zeros(n, bool); chosen[np.lexsort((tie[:, j], -s[:, j]))[:size]] = True
has, ax = Y[:, j] > 0, fig.add_axes([2 / W, 2 / H, 128 / W, 86 / H])
ids = np.unique(pd.read_csv(SEC / "realtime_weekly/inla_realtime_2024_zinb2_nb.csv.gz", usecols=["unique_id"], dtype=str).unique_id)
d = load_localities()
col = next(c for c in ("ids", "id", "unique_id", "uid") if c in d)
pos = pd.DataFrame({"lon": np.asarray(d["lon"]), "lat": np.asarray(d["lat"])}, index=np.asarray(d[col]).astype(str)).reindex(ids)
assert pos.notna().all().all() and len(ids) == n
pts = gpd.GeoSeries(gpd.points_from_xy(pos.lon, pos.lat), crs=4326).to_crs(PROJ)

states, muns = (g.to_crs(PROJ) for g in legal_amazon_gpkg())
muns.geometry.simplify(500).boundary.plot(ax=ax, color="#e2e2e2", lw=0.2, rasterized=True)
states.boundary.plot(ax=ax, color="#888", lw=0.55)
groups = [("Visited, had cases", chosen & has, ORANGE, "o"), ("Visited, no cases", chosen & ~has, "#8a8a8a", "o"), ("Not visited, had cases", ~chosen & has, "black", "x")]
pt = pd.concat([pd.DataFrame({"x": pts[m].x, "y": pts[m].y, "c": c, "mk": mk}) for _, m, c, mk in groups]).sample(frac=1, random_state=324)
for z, (x, y, c, mk) in enumerate(pt.itertuples(index=False)):                       # random drawing order, so that no group hides another
    ax.plot(x, y, mk, color=c, ms=2.3 if mk == "o" else 2.5, mew=0 if mk == "o" else 0.6, zorder=3 + z / 1e4)
for ab, (lon, lat) in STATES.items():
    q = gpd.GeoSeries(gpd.points_from_xy([lon], [lat]), crs=4326).to_crs(PROJ).iloc[0]
    ax.text(q.x, q.y, ab, ha="center", va="center", fontsize=8.5, weight="bold", color="#333", zorder=2.5,
            path_effects=[withStroke(linewidth=lw, foreground="white", alpha=0.22) for lw in np.arange(7, 1, -1)])
x0, y0, x1, y1 = states.total_bounds; w, h = x1 - x0, y1 - y0
ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal", anchor="SW"); ax.set_axis_off()
sx, sy = x0 + 0.03 * w, y0 + 0.05 * h                                                # scale bar and north arrow, empty south-west corner
for i, c in enumerate((TEXT, "white")):
    ax.add_patch(Rectangle((sx + i * 250e3, sy), 250e3, 0.014 * h, fc=c, ec=TEXT, lw=0.6))
for km in (0, 500):
    ax.text(sx + km * 1e3, sy + 0.024 * h, f"{km}" + (" km" if km else ""), ha="center", va="bottom", fontsize=7)
nx, ah, aw = sx + 720e3, 0.125 * h, 0.026 * w
for side, c in ((-1, TEXT), (1, "white")):
    ax.add_patch(Polygon([(nx, sy + ah), (nx + side * aw, sy), (nx, sy + 0.27 * ah)], closed=True, fc=c, ec=TEXT, lw=0.7))
ax.text(nx, sy + ah + 0.012 * h, "N", ha="center", va="bottom", fontsize=9, weight="bold")
X, y = 132, 70
fig.text(X / W, y / H, f"Visits in week {j + 1} of 2024", fontsize=9, weight="bold")
for lab, m, c, mk in groups:
    y -= 10
    fig.add_artist(Line2D([(X + 1.5) / W], [(y + 1) / H], marker=mk, ms=5, color=c, mew=1.2 if mk == "x" else 0, ls=""))
    cases = Y[m, j].sum()
    fig.text((X + 5) / W, y / H, lab, fontsize=8.4)
    fig.text((X + 5) / W, (y - 4) / H, f"{m.sum():,} localities" + (f", {cases:,.0f} cases" if cases else ""), fontsize=7.8, color="#555")
print("week", j + 1, "share", share[j].round(3), "median", np.median(share).round(3), {g[0]: (int(g[1].sum()), int(Y[g[1], j].sum())) for g in groups})
save(fig, "Figs/Supplementary", "FigureS11")
