"""Figure S3: where cases are over the years. The case-weighted centre by year on the Amazon map (A) and zoomed in (B); turnover of the top
localities (C-F) and the fixed core with its shifting fringe (G), from the tables written by analysis/persistence.py (spread report, pages 2-3).

    python3 src/plots/paper/figureS3.py

Centre = mean locality position weighted by the year's cases, as in analysis/persistence.py (spread report, page 1),
whose saved values it must match. Also prints the distances moved and the states' shares of cases.
"""
from common import *  # noqa: F401,F403
import geopandas as gpd
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon, Rectangle
from matplotlib.patheffects import withStroke
from matplotlib.ticker import PercentFormatter
from cases_matrix import legal_amazon_gpkg, load
from figure1 import COLS, R, STATES, letter, strip
from persistence import decay_fit
from spread_maps import PROJ

d = load()
yrs = np.unique(d["year"])
Y = np.column_stack([d["C"][:, d["year"] == y].sum(1) for y in yrs]).astype(float)
W = Y / Y.sum(0)
lat, lon = d["lat"] @ W, d["lon"] @ W
r = pd.read_csv(ROOT / "results/persistence/persistence_by_year.csv")
assert np.allclose(r.centre_lat, lat, atol=0.006) and np.allclose(r.centre_lon, lon, atol=0.006), "differs from the report"
p = gpd.GeoSeries(gpd.points_from_xy(lon, lat), crs=4326).to_crs(PROJ)
x, y = p.x.to_numpy(), p.y.to_numpy()
pd.DataFrame({"year": yrs, "centre_lat": lat, "centre_lon": lon, "x_m": x, "y_m": y}).to_csv(OUT / "figureS3_centres.csv", index=False)
step = np.hypot(np.diff(x), np.diff(y)) / 1e3
print(pd.DataFrame({"year": yrs, "lat": lat.round(2), "lon": lon.round(2), "km_from_2003": (np.hypot(x - x[0], y - y[0]) / 1e3).round(),
                    "east_km": ((x - x[0]) / 1e3).round(), "north_km": ((y - y[0]) / 1e3).round(), "step_km": np.r_[np.nan, step.round()]}).to_string(index=False))
print((100 * pd.DataFrame(W, columns=yrs).groupby(d["state"]).sum()[[2003, 2005, 2010, 2016, 2020, 2024]]).round(1).to_string())

states, muns = (g.to_crs(PROJ) for g in legal_amazon_gpkg())
amazon = muns.geometry.make_valid().buffer(200).union_all().buffer(-200).simplify(1000)
amazon = max(amazon.geoms, key=lambda g: g.area) if amazon.geom_type == "MultiPolygon" else amazon
x0, y0, x1, y1 = amazon.bounds
pad = 45e3
bx0, bx1, by0, by1 = x.min() - pad, x.max() + 1.6 * pad, y.min() - pad, y.max() + pad
grow = 0.86 * (bx1 - bx0) - (by1 - by0)                                          # taller box, for context: fills the panel
by0, by1 = by0 - 0.5 * grow, by1 + 0.5 * grow

W_, H_, LOW = 180, 208, 124                                                      # mm; C-G take the lower 124 mm
fig = plt.figure(figsize=(W_ * MM, H_ * MM))
up = lambda x, y, w, h: fig.add_axes([x, (LOW + 84 * y) / H_, w, 84 * h / H_])  # noqa: E731    # fractions of the top 84 mm
low = lambda x, y, w, h: fig.add_axes([x, LOW * y / H_, w, LOW * h / H_])        # noqa: E731    # fractions of the lower part
A = up(0.005, 0.02, 0.56, 0.93)
B = up(0.60, 0.17, 0.385, 0.78)
CM, norm = plt.get_cmap("plasma"), plt.Normalize(yrs[0], yrs[-1] + 2.5)          # stops short of the palest yellow


def base(ax, lw):
    muns.boundary.plot(ax=ax, color="#dcdcdc", lw=0.2 * lw, rasterized=True)
    states.boundary.plot(ax=ax, color="#888", lw=0.55 * lw)
    ax.set_aspect("equal"); ax.grid(False); ax.set_xticks([]); ax.set_yticks([])


def path(ax, s, lw):
    for i in range(len(x) - 1):
        ax.plot(x[i:i + 2], y[i:i + 2], color=CM(norm(yrs[i])), lw=lw, solid_capstyle="round", zorder=4)
    ax.scatter(x, y, c=yrs, cmap=CM, norm=norm, s=s, ec="white", lw=0.4, zorder=5)


def scale_bar(ax, sx, sy, km, h):
    for i, c in enumerate((TEXT, "white")):
        ax.add_patch(Rectangle((sx + i * km * 500, sy), km * 500, 0.014 * h, fc=c, ec=TEXT, lw=0.6, zorder=6))
    for v in (0, km):
        ax.text(sx + v * 1e3, sy + 0.024 * h, f"{v}" + (" km" if v else ""), ha="center", va="bottom", fontsize=7, zorder=6)


base(A, 1); gpd.GeoSeries([amazon], crs=PROJ).boundary.plot(ax=A, color="#555", lw=0.7)
path(A, 7, 0.9)
A.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fc="none", ec=TEXT, lw=0.8, zorder=6))
for ab, ll in {**STATES, "AM": (-68.6, -4.6)}.items():                         # AM: clear of the box
    q = gpd.GeoSeries(gpd.points_from_xy([ll[0]], [ll[1]]), crs=4326).to_crs(PROJ).iloc[0]
    A.text(q.x, q.y, ab, ha="center", va="center", fontsize=8.5, weight="bold", color="#333", zorder=2.5,
           path_effects=[withStroke(linewidth=k, foreground="white", alpha=0.22) for k in np.arange(7, 1, -1)])
w, h = x1 - x0, y1 - y0
A.set_xlim(x0, x1); A.set_ylim(y0, y1); A.set_axis_off(); A.set_anchor("NW")
scale_bar(A, x0 + 0.72 * w, y0 + 0.01 * h, 500, h)
nx, sy, ah, aw = x0 + 0.95 * w, y0 + 0.01 * h, 0.125 * h, 0.026 * w
for side, c in ((-1, TEXT), (1, "white")):
    A.add_patch(Polygon([(nx, sy + ah), (nx + side * aw, sy), (nx, sy + 0.27 * ah)], closed=True, fc=c, ec=TEXT, lw=0.7))
A.text(nx, sy + ah + 0.012 * h, "N", ha="center", va="bottom", fontsize=9, weight="bold")

base(B, 1.6); path(B, 24, 1.4)
B.set_xlim(bx0, bx1); B.set_ylim(by0, by1); B.set_anchor("N")
for s in B.spines.values():
    s.set_visible(True); s.set_color(TEXT); s.set_linewidth(0.8)
# year labels: each takes the free spot nearest its point (away from points, path and earlier labels)
fig.canvas.draw()
px = B.transData.transform(np.c_[x, y]); k = fig.dpi / 72
seg = np.concatenate([np.linspace(px[i], px[i + 1], 25) for i in range(len(px) - 1)])
taken = []
for i, yv in enumerate(yrs):
    best = None
    for rad in (9, 12, 15, 19):
        for ang in np.linspace(0, 2 * np.pi, 24, endpoint=False):
            c = px[i] + k * rad * np.array([1.25 * np.cos(ang), np.sin(ang)])
            hw, hh = 8.2 * k, 3.6 * k
            inside = lambda q, m=0: ((np.abs(q[:, 0] - c[0]) < hw + m) & (np.abs(q[:, 1] - c[1]) < hh + m)).sum()
            clash = sum(abs(c[0] - t[0]) < 2 * hw and abs(c[1] - t[1]) < 2 * hh for t in taken)
            cost = 60 * clash + 25 * inside(px, 2 * k) + 2 * inside(seg) + 0.5 * rad
            if best is None or cost < best[0]:
                best = (cost, c, rad)
    taken.append(best[1])
    q = B.transData.inverted().transform(best[1])
    if best[2] > 9:
        B.plot([x[i], q[0]], [y[i], q[1]], color="#555", lw=0.5, zorder=4.5)       # leader line to a label further off
    B.text(*q, str(yv), fontsize=7, ha="center", va="center", color=TEXT, zorder=7, weight="bold" if yv in (yrs[0], yrs[-1]) else "normal",
           path_effects=[withStroke(linewidth=1.6, foreground="white")])
scale_bar(B, bx0 + 0.74 * (bx1 - bx0), by0 + 0.05 * (by1 - by0), 100, by1 - by0)
cax = up(0.66, 0.10, 0.27, 0.022)
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CM), cax=cax, orientation="horizontal")
cax.set_xlim(yrs[0], yrs[-1]); cb.set_ticks([2003, 2010, 2017, 2024]); cb.outline.set_visible(False); cax.tick_params(length=2, labelsize=7.2)
letter(A, "a", x=0); letter(B, "b", x=-14)

N = 15221
CM, norm = plt.get_cmap("viridis"), plt.Normalize(2003, 2025)

# C-E: share of a start year's top localities still in the top k years later
for i, s in enumerate((1, 5, 10)):
    d = pd.read_csv(R / f"top{s}_decay.csv")
    ax = low(0.085 + i * 0.277, 0.60, 0.255, 0.355)
    for a, q in d.groupby("start"):
        ax.plot(q.lag, q.still_top, "-o", ms=1.5, lw=0.7, color=CM(norm(a)), alpha=0.85)
    w, fast, slow, curve = decay_fit(d)
    t = np.linspace(0, d.lag.max(), 200)
    ax.plot(t, curve(t), "--", color="black", lw=1.2)
    ax.text(0.97, 0.96, f"Top {s}%\n({int(np.ceil(s / 100 * N)):,} localities)", transform=ax.transAxes, ha="right", va="top", fontsize=8)
    ax.set_ylim(0, 1.02); ax.set_xlim(0, 21.5); ax.set_xticks(range(0, 21, 5)); ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    if i == 0:
        ax.set_ylabel("Still in the top group")
        ax.plot([0.45, 0.57], [0.74, 0.74], "--", color="black", lw=1.2, transform=ax.transAxes)
        ax.text(0.60, 0.74, "fitted curve", transform=ax.transAxes, va="center", fontsize=7.2)
    else:
        ax.tick_params(labelleft=False)
    if i == 1:
        ax.set_xlabel("Years after the start year")
    letter(ax, "cde"[i], x=-36 if i == 0 else -4)
    m = d.groupby("lag").still_top.mean()
    print(f"top {s}%: mean still in after 1, 5, 10, 21 years {m[[1, 5, 10, 21]].round(3).tolist()}; fit w={w:.2f} fast={fast:.2f} slow={slow:.1f} years")
cax = low(0.915, 0.62, 0.013, 0.27)
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CM), cax=cax); cb.outline.set_visible(False)
cax.set_ylim(2003, 2023); cb.set_ticks([2003, 2008, 2013, 2018, 2023]); cax.tick_params(length=2, labelsize=7.2)
cax.set_title("Start\nyear", fontsize=7.5, pad=5, loc="left")

# F: localities holding 90% of each year's cases
y = pd.read_csv(R / "churn_by_year.csv")
bc = pd.read_csv(R / "churn_by_years_in_top10.csv")
anyc = int(bc.localities_with_any_case.iloc[0])
ax = low(0.085, 0.065, 0.375, 0.40)
new = np.minimum(y.set90.cumsum(), anyc)
ax.axhline(anyc, color="#aaa", lw=0.8)
ax.text(2024.5, anyc + 200, f"Localities with any case, 2003–2024: {anyc:,}", ha="right", va="bottom", fontsize=7.2, color="#555")
k = int((new >= anyc).to_numpy().argmax()) + 1                                  # up to the ceiling
ax.plot(y.year[:k], new[:k], ":", color="#777", lw=1.3); ax.plot(y.year, y.ever_in_set90, "-o", color="#a6377d", ms=2.2, lw=1.3)
ax.plot(y.year, y.set90, "-o", color="#4d4d4d", ms=2.2, lw=1.3)
ax.text(2007.2, 9300, "If all were new\neach year", fontsize=7.2, color="#555", va="center", ha="left")
ax.text(2024.3, y.ever_in_set90.iloc[-1] + 500, f"In the group in any year so far: {y.ever_in_set90.iloc[-1]:,}", fontsize=7.2, color="#a6377d", ha="right", va="bottom")
ax.text(2024.3, y.set90.iloc[-1] + 650, f"In the group that year: {y.set90.iloc[-1]:,}", fontsize=7.2, color="#4d4d4d", ha="right", va="bottom")
ax.set_ylim(0, 13600); ax.set_xlim(2002.5, 2024.7); ax.set_xticks(range(2004, 2025, 5)); ax.yaxis.set_major_formatter("{x:,.0f}")
ax.set_ylabel("Localities holding 90% of cases")
letter(ax, "f", x=-36)
print(y.iloc[[0, -1]].to_string(), "\nnew per year, last 10:", y.ever_in_set90.diff().tail(10).mean())

# G: each year's cases by the locality's total years in the top 10% (same groups and colours as Figure 1A)
sh = pd.read_csv(R / "churn_share_by_year.csv", dtype={"years_in_top10": str})
labs = bc.years_in_top10.tolist(); cols = ["#dedede"] + COLS[::-1]
piv = sh.pivot(index="year", columns="years_in_top10", values="share_of_cases")[labs[::-1]]
assert np.allclose(piv.sum(1), 1, atol=1e-3)
ax = low(0.555, 0.155, 0.425, 0.31)
ax.stackplot(piv.index, piv.T.to_numpy(), colors=cols[::-1])
ax.set_ylim(0, 1); ax.set_xlim(2003, 2024); ax.set_xticks(range(2004, 2025, 5)); ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
ax.set_ylabel("Share of the year's cases")
strip(ax, 0, -0.30, 1, 0.06, [(c, l.replace("-", "–"), f"{n:,}") for c, l, n in zip(cols, labs, bc.localities)], "Years in the top 10%, 2003–2024 (localities)")
letter(ax, "g", x=-34)
print(bc.to_string(), "\n", piv.iloc[[0, -1]].round(3).to_string())
save(fig, "Figs/Supplementary", "FigureS3")
