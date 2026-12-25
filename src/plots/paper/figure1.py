"""Figure 1: the key points of results/persistence/spread_report.pdf. Reads the tables written by analysis/persistence.py
and analysis/spread_tests.py; the map uses analysis/spread_maps.py's groups.   python src/plots/paper/figure1.py
"""
from common import *  # noqa: F401,F403
import geopandas as gpd
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Polygon, Rectangle
from matplotlib.patheffects import withStroke
import persistence
import spread_tests
import timing
from scipy import sparse
from scipy.spatial import cKDTree
from cases_matrix import legal_amazon_gpkg, load
from spread_maps import GROUPS, PROJ, top10_years

R = ROOT / "results/persistence"
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5})
# state label positions (lon, lat), placed where few localities are drawn
STATES = {"AC": (-69.3, -9.7), "AM": (-64.6, -5.3), "RR": (-62.3, 1.5), "RO": (-62.6, -11.3), "PA": (-51.7, -6.2), "AP": (-51.9, 1.6),
          "MT": (-55.6, -13.0), "TO": (-48.3, -10.2), "MA": (-45.2, -5.0)}
# one palette per panel, so that no colour carries a meaning over from another panel
GREYS = ("#a6a6a6", "#7d7d7d", "#4d4d4d", "#111111")                                   # B: 50, 75, 90, 99% of cases
PURPLES = ("#f3e3b8", "#e6e4f1", "#cdcae4", "#b0abd3", "#9187c0", "#7360ab")           # C: never, 1, 2-3, 4-6, 7-10, 11+
CRIMSON = LinearSegmentedColormap.from_list("e", ["#5f6f7a", "#ffffff", "#b5123e"])    # F: slate below 1, crimson above
COLS = ["#08519c", "#3182bd", "#6baed6", "#e6550d", "#fdae6b"]


def letter(ax, a, x=-37):
    ax.annotate(a.upper(), (0, 1), xytext=(x, 1), xycoords="axes fraction", textcoords="offset points", fontsize=11, weight="bold",
                va="bottom", annotation_clip=False)


def strip(ax, x, y, w, h, items, head):
    """An ordered colour strip as legend, in axes coordinates: items = (colour, label, count) from left to right."""
    t = dict(transform=ax.transAxes, clip_on=False)
    dy = 0.3 * h                                                               # small gap around the strip
    ax.text(x, y + h + 1.5 * dy, head, fontsize=7.8, va="bottom", ha="left", **t)
    k = w / len(items)
    for i, (c, lab, cnt) in enumerate(items):
        ax.add_patch(Rectangle((x + i * k, y), k, h, fc=c, ec="white", lw=0.8, **t))
        ax.text(x + (i + 0.5) * k, y - dy, lab + (f"\n({cnt})" if cnt else ""), fontsize=7.2, va="top", ha="center", linespacing=1.25, **t)


def the_map(ax):
    d = load()
    count = top10_years(d)[0]
    states, muns = (g.to_crs(PROJ) for g in legal_amazon_gpkg())
    amazon = muns.geometry.make_valid().buffer(200).union_all().buffer(-200).simplify(1000)
    if amazon.geom_type == "MultiPolygon":
        amazon = max(amazon.geoms, key=lambda g: g.area)
    amazon = gpd.GeoSeries([amazon], crs=PROJ)
    muns.geometry.simplify(500).boundary.plot(ax=ax, color="#dcdcdc", lw=0.2, rasterized=True)
    states.boundary.plot(ax=ax, color="#888", lw=0.55)
    amazon.boundary.plot(ax=ax, color="#555", lw=0.7)
    pts = gpd.GeoSeries(gpd.points_from_xy(d["lon"], d["lat"]), crs=4326).to_crs(PROJ)
    hs = []
    for (lo, hi, lab), c in list(zip(GROUPS, COLS))[::-1]:
        k = (count >= lo) & (count <= hi)
        ax.scatter(pts[k].x, pts[k].y, s=1.3, color=c, lw=0, rasterized=True, zorder=3)      # 1.1 pt wide: not to scale
        hs.append((c, lab.replace("-", "–"), f"{k.sum():,}"))
    for ab, (lon, lat) in STATES.items():
        q = gpd.GeoSeries(gpd.points_from_xy([lon], [lat]), crs=4326).to_crs(PROJ).iloc[0]
        assert states[states.contains(q)].shape[0] == 1, ab
        ax.text(q.x, q.y, ab, ha="center", va="center", fontsize=8.5, weight="bold", color="#333", zorder=2.5,
                path_effects=[withStroke(linewidth=lw, foreground="white", alpha=0.22) for lw in np.arange(7, 1, -1)])   # soft white glow
    x0, y0, x1, y1 = amazon.total_bounds
    w, h = x1 - x0, y1 - y0
    ax.set_xlim(x0, x1); ax.set_ylim(y0 - 0.25 * h, y1); ax.set_aspect("equal", anchor="NW"); ax.set_axis_off(); ax.set_xticks([]); ax.set_yticks([])
    strip(ax, 0.0, 0.075, 0.56, 0.026, hs, "Years in the top 10%, 2003–2024 (localities)")
    # scale bar (500 km) and north arrow, in the empty corner below Tocantins
    sx, sy = x0 + 0.72 * w, y0 + 0.01 * h
    for i, c in enumerate((TEXT, "white")):
        ax.add_patch(Rectangle((sx + i * 250e3, sy), 250e3, 0.014 * h, fc=c, ec=TEXT, lw=0.6))
    for km in (0, 500):
        ax.text(sx + km * 1e3, sy + 0.024 * h, f"{km}" + (" km" if km == 500 else ""), ha="center", va="bottom", fontsize=7)
    nx, ah, aw = x0 + 0.95 * w, 0.125 * h, 0.026 * w                   # a two-tone arrowhead with a notched base
    for side, c in ((-1, TEXT), (1, "white")):
        ax.add_patch(Polygon([(nx, sy + ah), (nx + side * aw, sy), (nx, sy + 0.27 * ah)], closed=True, fc=c, ec=TEXT, lw=0.7, joinstyle="miter"))
    ax.text(nx, sy + ah + 0.012 * h, "N", ha="center", va="bottom", fontsize=9, weight="bold")
    return len(count)


def onsets_within(km=10):
    """analysis/spread_tests.py's onset_table(), with neighbours = every other locality within `km` instead of the 6 nearest."""
    d = load()
    xy, C = spread_tests.xy_km(d["lat"], d["lon"]), d["C"].astype(float)
    tree = cKDTree(xy)
    A = tree.sparse_distance_matrix(tree, km, output_type="coo_matrix")
    keep = A.row != A.col                                                  # pairs at distance 0 count too
    A = sparse.csr_matrix((np.ones(keep.sum()), (A.row[keep], A.col[keep])), (len(xy), len(xy)))
    near, has = A @ C, np.asarray(A.sum(1)).ravel() > 0
    t = np.arange(3, C.shape[1])
    risk = (C[:, t - 1] == 0) & (C[:, t - 2] == 0) & (C[:, t - 3] == 0)
    f = pd.DataFrame({"cases": pd.cut(near[:, t - 1][risk], [-0.5, 0.5, 4.5, 19.5, np.inf], labels=["0", "1–4", "5–19", "20+"]),
                      "onset": C[:, t][risk] > 0, "has": np.repeat(has[:, None], len(t), 1)[risk]})
    tab = f.groupby("cases", observed=True).onset.agg(["mean", "size"])
    print(f"{has.mean():.1%} of localities have another within {km} km\n{tab}")
    print("only localities with a neighbour:", f[f.has].groupby("cases", observed=True).onset.mean().round(4).to_dict())
    tab.to_csv(OUT / f"figureS4_onsets_within_{km}km.csv")
    return tab


def main():
    fig = plt.figure(figsize=(180 * MM, 150 * MM), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.01, hspace=0.01)
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.75, 1])
    g = top.add_gridspec(2, 2, height_ratios=[1, 1.3], width_ratios=[1.62, 1])
    g2 = bottom.add_gridspec(1, 5, width_ratios=[1, 0.05, 1, 0.05, 1.42])           # columns 2 and 4: gaps
    r = pd.read_csv(R / "persistence_by_year.csv")

    ax = top.add_axes([0.006, 0.0, 0.55, 0.95])                        # placed by hand: fills the left side
    n = the_map(ax)
    letter(ax, "a", x=0)

    ax = top.add_subplot(g[0, 1])
    for q, c in zip((50, 75, 90, 99), GREYS):
        y = 100 * r[f"localities_for_{q}pct_of_cases"] / n
        ax.plot(r.year, y, "-o", ms=2, lw=1.2, color=c)
        ax.text(2024.4, y.iloc[-1], f"{q}% of cases", va="center", color=c, fontsize=7.2)
    ax.set_xlim(2002.5, 2032); ax.set_xticks(range(2004, 2025, 5)); ax.set_ylim(0); ax.yaxis.set_major_formatter("{x:.0f}%"); ax.set_ylabel("Share of all localities")
    print((100 * r.iloc[-1][[f"localities_for_{q}pct_of_cases" for q in (50, 75, 90, 99)]] / n).round(1).to_string())
    letter(ax, "b")

    ax = top.add_subplot(g[1, 1])                          # the report's page 3, right panel, without its text boxes
    by, bc = pd.read_csv(R / "churn_by_year.csv"), pd.read_csv(R / "churn_by_years_in_top10.csv")
    past = pd.read_csv(R / "past_share_by_year.csv", dtype={"years_before_in_top10": str})
    persistence.past_figure(past, ax, p_null=by.top10.max() / bc.localities_with_any_case.iloc[0])
    for t in list(ax.texts):
        t.remove()
    for ln in ax.lines:
        ln.set_linewidth(0.8)
        ln.set_color("black")
    ax.get_legend().remove()
    assert len(ax.collections) == len(PURPLES)
    for band, c in zip(ax.collections, PURPLES[::-1]):                    # stacked from 11+ (bottom) to never (top)
        band.set_facecolor(c)
    strip(ax, 0, -0.335, 1, 0.055, [(c, l, "") for c, l in zip(PURPLES, ("never", "1", "2–3", "4–6", "7–10", "11+"))], "Earlier years in the top 10%")
    ax.plot([0.73, 0.81], [-0.23, -0.23], "--", color="#222", lw=0.8, transform=ax.transAxes, clip_on=False)
    ax.text(0.83, -0.23, "if random", transform=ax.transAxes, va="center", fontsize=7.2)
    ax.set_xticks(range(2004, 2025, 5)); ax.tick_params(labelsize=7.5)
    ax.set_xlabel(""); ax.set_ylabel("Share of the year's cases", fontsize=8)
    ax.set_title("", loc="left")
    letter(ax, "c")
    print(past[past.year == 2024].to_string(index=False))

    ax = bottom.add_subplot(g2[0, 0]); timing.lengths(ax); letter(ax, "d", x=-39)
    ax = bottom.add_subplot(g2[0, 2]); timing.returns(ax); letter(ax, "e", x=-35)

    ax = bottom.add_subplot(g2[0, 4])
    k = pd.read_csv(R / "knox.csv")
    k = k[k.null == "shuffle within mun"]
    z = k.pivot(index="band_km", columns="lag_months", values="ratio").loc[k.band_km.unique()]
    im = ax.imshow(z, cmap=CRIMSON, vmin=0.65, vmax=1.35, aspect="auto")
    for (i, j), x in np.ndenumerate(z.to_numpy()):
        ax.text(j, i, f"{x:.2f}", ha="center", va="center", fontsize=7, color="white" if x > 1.2 else TEXT)
    ax.set_yticks(range(len(z)), [b.replace("-", "–") + " km" for b in z.index]); ax.set_xticks(range(z.shape[1]), z.columns); ax.tick_params(length=0)
    ax.grid(False); ax.set_xlabel("Months between onsets in two localities")
    bottom.colorbar(im, ax=ax, label="Observed / expected pairs", shrink=0.9)
    letter(ax, "f", x=-46)
    save(fig, "Figs/Main", "Figure1")


if __name__ == "__main__":
    main()
