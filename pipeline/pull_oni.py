"""El Niño index for one month from NOAA CPC: the ONI, plus the monthly Niño 3.4 anomaly.

    python pipeline/pull_oni.py --month 2025-01      ->  <out_dir>/2025-01/oni.csv
    python pipeline/pull_oni.py --compare            ->  compares NOAA's ONI with the oniMonthly.csv the model used

The ONI is a 3-month running mean, published once the third month is in. Whether a month's ONI is
known in time depends on which month a season is assigned to (oni.season_month in config.yml):
run --compare once to see which convention oniMonthly.csv follows.
"""
import argparse
import io
import os
import urllib.request

import pandas as pd

from common import load_config, month_dir, parse_month

SEASONS = ["DJF", "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ"]


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "malaria-targeting-pipeline"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode()


def oni_table(cfg):
    """NOAA ONI by season, assigned to a calendar month: centre month (DJF -> Jan) or end month (DJF -> Feb)."""
    t = pd.read_csv(io.StringIO(fetch(cfg["oni"]["oni_url"])), sep=r"\s+")   # SEAS YR TOTAL ANOM
    shift = {"center": 0, "end": 1}[cfg["oni"]["season_month"]]
    centre = t["SEAS"].map({s: i + 1 for i, s in enumerate(SEASONS)})        # DJF -> 1 (January)
    m = centre + shift
    yr = t["YR"] + (m > 12)          # NOAA files NDJ under the December year; its end month is next January
    return pd.DataFrame({"year": yr, "month": (m - 1) % 12 + 1, "ONI": t["ANOM"]})


def nino34_table(cfg):
    t = pd.read_csv(io.StringIO(fetch(cfg["oni"]["nino34_url"])), sep=r"\s+")  # YR MON NINO3.4 ClimAdjust ANOM
    return pd.DataFrame({"year": t["YR"], "month": t["MON"], "nino34_anom": t["ANOM"]})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--month", help="YYYY-MM")
    ap.add_argument("--compare", action="store_true")
    args = ap.parse_args()
    cfg = load_config()

    if args.compare:
        orig = pd.read_csv(os.path.expanduser(cfg["oni"]["history_file"])).rename(columns={"Year": "year", "Month": "month", "ONI": "orig"})
        for conv in ("center", "end"):
            cfg["oni"]["season_month"] = conv
            j = orig.merge(oni_table(cfg), on=["year", "month"])
            print(f"season -> {conv:6s}: max |difference| = {(j.orig - j.ONI).abs().max():.3f} over {len(j)} months")
        j = orig.merge(nino34_table(cfg), on=["year", "month"])
        print(f"monthly Niño 3.4 anomaly: max |difference| = {(j.orig - j.nino34_anom).abs().max():.3f}")
        print("Set oni.season_month to the convention with a difference near 0 (none near 0 = oniMonthly.csv was built another way).")
        return

    if not args.month:
        raise SystemExit("Give --month YYYY-MM or --compare.")
    year, month = parse_month(args.month)
    oni = oni_table(cfg); n34 = nino34_table(cfg)
    row = oni[(oni.year == year) & (oni.month == month)].merge(n34, on=["year", "month"], how="outer")
    if row.empty:
        row = n34[(n34.year == year) & (n34.month == month)].assign(ONI=float("nan"))
    if row.empty:
        raise SystemExit(f"NOAA has neither the ONI nor the Niño 3.4 anomaly for {args.month} yet.")
    row = row.assign(year=year, month=month)[["year", "month", "ONI", "nino34_anom"]]
    if row["ONI"].isna().all():
        print(f"Note: the ONI season for {args.month} is not published yet; only the monthly anomaly is available.")
    out = month_dir(cfg, year, month) / "oni.csv"
    row.to_csv(out, index=False)
    print(f"Wrote {out}: {row.to_dict('records')[0]}")


if __name__ == "__main__":
    main()
