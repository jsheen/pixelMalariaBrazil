"""Mining area (m²) per 2 km locality buffer from MapBiomas Collection 11 mining, for one year.

    python pipeline/pull_mining.py --year 2024        ->  <out_dir>/mining_2024.csv
        (unique_id, year, garimpo_m2, industrial_m2, mining_m2)

Collection 11 (released 2 December 2026) maps mining 1985-2025. Pixel code ABCC: A = 1 garimpo (artisanal) or
2 industrial; B = 1 exposed soil or 2 revegetated; CC = substance. Both exposed and revegetated pixels count.
Not in the model yet: a candidate covariate. Collection 11 starts revising past years, so use one collection.
"""
import argparse
from pathlib import Path

from common import ee_init, load_config, localities, reduce_to_table


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", required=True, type=int)
    args = ap.parse_args()
    cfg = load_config(); c = cfg["mining"]
    ee = ee_init(cfg)

    code = ee.Image(c["asset"]).select(c["band_pattern"].format(year=args.year)).unmask(0)
    kind = code.divide(1000).floor()                       # 1 garimpo, 2 industrial
    ha = ee.Image.pixelArea()
    img = ha.multiply(kind.eq(1)).rename("garimpo_m2").addBands(ha.multiply(kind.eq(2)).rename("industrial_m2"))

    df = reduce_to_table(ee, img, cfg, localities(cfg), ee.Reducer.sum(), c["scale_m"], "Mining")
    df["year"] = args.year
    df["mining_m2"] = df.garimpo_m2 + df.industrial_m2
    df = df[["unique_id", "year", "garimpo_m2", "industrial_m2", "mining_m2"]].round(0)
    Path(cfg["out_dir"]).mkdir(parents=True, exist_ok=True)
    out = Path(cfg["out_dir"]) / f"mining_{args.year}.csv"
    df.to_csv(out, index=False)
    print(f"Wrote {out}: {(df.mining_m2 > 0).sum():,} localities with mining in the buffer "
          f"({(df.garimpo_m2 > 0).sum():,} garimpo, {(df.industrial_m2 > 0).sum():,} industrial); "
          f"{df.garimpo_m2.sum() / 1e6:.1f} km² garimpo, {df.industrial_m2.sum() / 1e6:.1f} km² industrial")


if __name__ == "__main__":
    main()
