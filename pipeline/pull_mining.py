"""Mining in each locality's 2 km buffer, from MapBiomas Collection 11 mining, for many years in one pass.

    python pipeline/pull_mining.py --years 2002-2024      ->  <out_dir>/mining_<year>.csv, one file per year
    python pipeline/pull_mining.py --years 2024              (unique_id, year, garimpo_m2, garimpo_active_m2,
                                                               industrial_m2, mining_m2, any_mining)

Collection 11 (released 2 December 2026) maps mining 1985-2025, one band per year. Pixel code ABCC: A = 1 garimpo
(artisanal) or 2 industrial; B = 1 exposed soil (active) or 2 revegetated; CC = substance. Every year's bands are
stacked into one image and summed over each buffer once, so all years cost about as much as one. any_mining is 1
if the buffer has any mining pixel that year. Collection 11 revises past years: use one collection throughout.
"""
import argparse
from pathlib import Path

from common import ee_init, load_config, localities, reduce_to_table


def years_arg(s):
    a, _, b = s.partition("-")
    return list(range(int(a), int(b or a) + 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", required=True, type=years_arg, help="a year or a range, e.g. 2002-2024")
    args = ap.parse_args()
    cfg = load_config(); c = cfg["mining"]
    ee = ee_init(cfg)

    asset = ee.Image(c["asset"])
    ha = ee.Image.pixelArea()
    bands = []
    for y in args.years:
        code = asset.select(c["band_pattern"].format(year=y)).unmask(0)
        kind = code.divide(1000).floor()                     # 1 garimpo, 2 industrial
        state = code.divide(100).floor().mod(10)             # 1 exposed (active), 2 revegetated
        bands += [ha.multiply(kind.eq(1)).rename(f"garimpo_m2_{y}"),
                  ha.multiply(kind.eq(1).And(state.eq(1))).rename(f"garimpo_active_m2_{y}"),
                  ha.multiply(kind.eq(2)).rename(f"industrial_m2_{y}")]
    img = ee.Image.cat(bands)

    df = reduce_to_table(ee, img, cfg, localities(cfg), ee.Reducer.sum(), c["scale_m"], f"Mining {len(args.years)} years")
    out_dir = Path(cfg["out_dir"]); out_dir.mkdir(parents=True, exist_ok=True)
    for y in args.years:
        d = df[["unique_id"]].copy()
        d["year"] = y
        for v in ("garimpo_m2", "garimpo_active_m2", "industrial_m2"):
            d[v] = df[f"{v}_{y}"].fillna(0).round(0)
        d["mining_m2"] = d.garimpo_m2 + d.industrial_m2
        d["any_mining"] = (d.mining_m2 > 0).astype(int)
        d.to_csv(out_dir / f"mining_{y}.csv", index=False)
        print(f"  {y}: {d.any_mining.sum():,} localities with mining in the buffer "
              f"({(d.garimpo_m2 > 0).sum():,} garimpo, {(d.garimpo_active_m2 > 0).sum():,} active garimpo, "
              f"{(d.industrial_m2 > 0).sum():,} industrial)")
    print(f"Wrote {out_dir}/mining_<year>.csv for {args.years[0]}-{args.years[-1]}")


if __name__ == "__main__":
    main()
