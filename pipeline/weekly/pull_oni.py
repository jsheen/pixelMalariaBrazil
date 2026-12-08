"""El Niño index for the weekly pipeline: NOAA's ONI (and monthly Niño 3.4 anomaly) for one calendar month,
using the functions of pipeline/pull_oni.py unchanged. The ONI is monthly; build_week.R gives each epi week the
ONI_lag1 of the calendar month holding the week's Wednesday (the ONI of the month before), as in the monthly data.

    python pipeline/weekly/pull_oni.py --month 2025-01      ->  <out_dir>/oni/2025-01.csv
"""
import argparse
import importlib.util
from pathlib import Path

from epiweek import HERE, common, load_config

_spec = importlib.util.spec_from_file_location("monthly_pull_oni", HERE.parent / "pull_oni.py")
monthly = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(monthly)   # pipeline/pull_oni.py


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--month", required=True, help="YYYY-MM")
    args = ap.parse_args()
    cfg = load_config()
    year, month = common.parse_month(args.month)
    oni = monthly.oni_table(cfg); n34 = monthly.nino34_table(cfg)
    row = oni[(oni.year == year) & (oni.month == month)].merge(n34, on=["year", "month"], how="outer")
    if row.empty:
        row = n34[(n34.year == year) & (n34.month == month)].assign(ONI=float("nan"))
    if row.empty:
        raise SystemExit(f"NOAA has neither the ONI nor the Niño 3.4 anomaly for {args.month} yet.")
    row = row.assign(year=year, month=month)[["year", "month", "ONI", "nino34_anom"]]
    d = Path(cfg["out_dir"]) / "oni"; d.mkdir(parents=True, exist_ok=True)
    out = d / f"{args.month}.csv"
    row.to_csv(out, index=False)
    print(f"Wrote {out}: {row.to_dict('records')[0]}")


if __name__ == "__main__":
    main()
