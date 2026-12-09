"""Maps of where the cases are, year by year, over the Legal Amazon: state and municipality boundaries, and every
locality's 2 km buffer coloured by its cases per year. One page: 3-year periods side by side.
The black line is the case-weighted centre of the cases (analysis/persistence.py), up to the year shown.

    python analysis/spread_maps.py     -> results/persistence/spread_maps.pdf   (true positions: keep local)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cases_matrix import ROOT, legal_amazon_gpkg, load  # noqa: E402

OUT = ROOT / "results/persistence/spread_maps.pdf"
PROJ = 5880                                            # SIRGAS 2000 / Brazil Polyconic (metres), for the buffers


def main():
    summary_figure().savefig(OUT, dpi=200)
    print("Wrote", OUT)


def summary_figure():
    import geopandas as gpd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    d = load()
    years = np.unique(d["year"])
    Y = np.stack([d["C"][:, d["year"] == y].sum(1) for y in years], 1)        # locality x year
    states, muns = legal_amazon_gpkg()
    states, muns = states.to_crs(PROJ), muns.to_crs(PROJ)
    amazon = gpd.GeoSeries([muns.geometry.make_valid().buffer(200).union_all().buffer(-200)], crs=PROJ).simplify(1000)
    amazon = gpd.GeoSeries([max(amazon.iloc[0].geoms, key=lambda g: g.area)] if amazon.iloc[0].geom_type == "MultiPolygon"
                           else amazon, crs=PROJ)                     # the outer outline only
    muns["geometry"] = muns.geometry.simplify(500)
    pts = gpd.GeoSeries(gpd.points_from_xy(d["lon"], d["lat"]), crs=4326).to_crs(PROJ)
    buf = pts.buffer(2000, resolution=4)
    w = Y / Y.sum(0)
    cx, cy = (w * pts.x.to_numpy()[:, None]).sum(0), (w * pts.y.to_numpy()[:, None]).sum(0)
    norm = LogNorm(1, max(Y.max(), 10))
    cmap = plt.get_cmap("inferno_r")
    xmin, ymin, xmax, ymax = amazon.total_bounds

    def panel(ax, cases, upto, title):
        muns.boundary.plot(ax=ax, color="#d4d4d4", lw=0.15, rasterized=True)
        states.boundary.plot(ax=ax, color="#888", lw=0.5)
        buf[cases == 0].plot(ax=ax, color="#e6e6e6", edgecolor="#e6e6e6", lw=0.2, rasterized=True)
        k = np.flatnonzero(cases > 0)
        k = k[np.argsort(cases[k])]                                       # hotspots drawn on top
        col = cmap(norm(np.maximum(cases[k], 1)))
        buf.iloc[k].plot(ax=ax, color=col, edgecolor=col, lw=0.6, rasterized=True)
        amazon.boundary.plot(ax=ax, color="#2a7a3a", lw=1.0, zorder=4)
        ax.plot(cx[:upto + 1], cy[:upto + 1], color="k", lw=0.9, zorder=5)
        ax.plot(cx[upto], cy[upto], "o", ms=5, mfc="white", mec="k", zorder=6)
        ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax); ax.set_axis_off(); ax.set_aspect("equal")
        ax.set_title(title, fontsize=10, loc="left")

    def colorbar(fig, axes):
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        fig.colorbar(sm, ax=axes, shrink=0.6, label="Cases per year in the locality (grey: none)")

    periods = [years[i:i + 3] for i in range(0, len(years) - 1, 3)]
    periods = [p for p in periods if 2024 not in p] + [np.array([2024])]
    note = ("Each locality is its 2 km buffer, outlined so it shows at this scale. Green: Legal Amazon; dark grey: states; "
            "light grey: municipalities. Black line: case-weighted centre of the cases by year (dot: this period's last year).")
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.6), layout="constrained")
    for ax, p in zip(axes.flat, periods):
        i = np.searchsorted(years, p)
        panel(ax, Y[:, i].mean(1), i[-1], f"{p[0]}–{p[-1]}" if len(p) > 1 else str(p[0]))
    colorbar(fig, axes)
    fig.suptitle("Where the malaria cases were, by 3-year period (mean cases per year)", x=0.02, ha="left",
                 fontsize=14, weight="bold")
    fig.get_layout_engine().set(h_pad=0.15)
    fig.supxlabel(note, fontsize=8.5, color="#666", x=0.02, ha="left")
    return fig


def top10_years(d):
    """Per locality: years in the yearly top 10% (by cases; ties in unique_id order, as analysis/persistence.py),
    the longest unbroken run of such years, and the number of separate spells."""
    years = np.unique(d["year"])
    Y = np.stack([d["C"][:, d["year"] == y].sum(1) for y in years], 1)
    n = len(Y); k10 = int(np.ceil(0.1 * n))
    T = np.zeros_like(Y, dtype=bool)
    for j in range(len(years)):
        o = np.argsort(-Y[:, j], kind="stable")[:k10]
        T[o[Y[o, j] > 0], j] = True
    count = T.sum(1)
    run = np.zeros(n, int); cur = np.zeros(n, int); spells = np.zeros(n, int)
    for j in range(len(years)):
        spells += T[:, j] & ~(T[:, j - 1] if j else np.zeros(n, bool))
        cur = np.where(T[:, j], cur + 1, 0); run = np.maximum(run, cur)
    return count, run, spells, len(years)


GROUPS = [(16, 22, "16-22"), (11, 15, "11-15"), (6, 10, "6-10"), (3, 5, "3-5"), (1, 2, "1-2")]


def groups_figure():
    """One page: where the localities in each group of years-in-the-top-10% are, and how consecutive their years were."""
    import geopandas as gpd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = load()
    count, run, spells, ny = top10_years(d)
    states, muns = legal_amazon_gpkg()
    states, muns = states.to_crs(PROJ), muns.to_crs(PROJ)
    amazon = gpd.GeoSeries([muns.geometry.make_valid().buffer(200).union_all().buffer(-200)], crs=PROJ).simplify(1000)
    if amazon.iloc[0].geom_type == "MultiPolygon":
        amazon = gpd.GeoSeries([max(amazon.iloc[0].geoms, key=lambda g: g.area)], crs=PROJ)
    muns["geometry"] = muns.geometry.simplify(500)
    pts = gpd.GeoSeries(gpd.points_from_xy(d["lon"], d["lat"]), crs=4326).to_crs(PROJ)
    buf = pts.buffer(2000, resolution=4)
    xmin, ymin, xmax, ymax = amazon.total_bounds
    cols = ["#08519c", "#3182bd", "#6baed6", "#e6550d", "#fdae6b"]
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), layout="constrained")
    rows = []
    for ax, (lo, hi, lab), c in zip(axes.flat, GROUPS + [(None, None, None)], cols + [None]):
        muns.boundary.plot(ax=ax, color="#d9d9d9", lw=0.15, rasterized=True)
        states.boundary.plot(ax=ax, color="#888", lw=0.5)
        ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax); ax.set_axis_off(); ax.set_aspect("equal")
        if lab is None:                                                  # last panel: all groups together, core on top
            for (lo2, hi2, _), c2 in list(zip(GROUPS, cols))[::-1]:
                k = (count >= lo2) & (count <= hi2)
                buf[k].plot(ax=ax, color=c2, edgecolor=c2, lw=0.6, rasterized=True)
            ax.set_title("All groups (16-22 on top)", loc="left", fontsize=10)
        else:
            buf[count > 0].plot(ax=ax, color="#e3e3e3", edgecolor="#e3e3e3", lw=0.3, rasterized=True)
            k = (count >= lo) & (count <= hi)
            buf[k].plot(ax=ax, color=c, edgecolor=c, lw=0.7, rasterized=True)
            full = np.mean(run[k] == count[k])
            rows.append(dict(years_in_top10=lab, localities=int(k.sum()), median_longest_run=float(np.median(run[k])),
                             share_one_unbroken_spell=full, median_spells=float(np.median(spells[k]))))
            ax.set_title(f"In the top 10% for {lab} of {ny} years: {k.sum():,} localities\n"
                         f"longest unbroken run: median {np.median(run[k]):.0f} years; one unbroken spell: {full:.0%}; "
                         f"spells: median {np.median(spells[k]):.0f}", loc="left", fontsize=9.5)
        amazon.boundary.plot(ax=ax, color="#2a7a3a", lw=1.0, zorder=4)
    fig.suptitle("Where the localities that are often in the top 10% are, and whether their years were consecutive",
                 x=0.02, ha="left", fontsize=13, weight="bold")
    fig.supxlabel("Top 10% = the 1,523 localities with the most cases in a year (2003-2024). Light grey: every locality "
                  "ever in the top 10%. Each locality is its 2 km buffer, outlined so it shows. Spell = a run of "
                  "consecutive years in the top 10%.", fontsize=8.5, color="#555", x=0.02, ha="left")
    return fig, pd.DataFrame(rows)


if __name__ == "__main__":
    main()
