"""One PDF with the persistence and spread results: results/persistence/spread_report.pdf
  page 1  persistence of the hotspots by year       (analysis/persistence.py's table)
  page 2  turnover of the top 1%, 5%, 10%            (analysis/persistence.py's top*_decay.csv)
  page 3  travelling fringe and fixed core           (analysis/persistence.py's churn_*.csv)
  page 4  map of the cases by 3-year period          (analysis/spread_maps.py)
  page 5  map of the core and fringe, consecutive?   (analysis/spread_maps.py)
  page 6  local-spread and Knox tests                (analysis/spread_tests.py's tables)
  page 7  does older case history matter?            (analysis/memory_test.py's tables)
Run persistence.py, spread_tests.py and memory_test.py first (they write the tables); this only draws.   python analysis/spread_report.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import persistence  # noqa: E402
import spread_maps  # noqa: E402
import spread_tests  # noqa: E402
import memory_test  # noqa: E402
from cases_matrix import load  # noqa: E402

OUT = persistence.OUT


def main():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.backends.backend_pdf import PdfPages
    r = pd.read_csv(OUT / "persistence_by_year.csv")
    k1 = int(np.ceil(0.01 * len(load()["ids"])))           # top 1% of the localities
    with PdfPages(OUT / "spread_report.pdf") as pp:
        pp.savefig(persistence.figure(r, k1, int(r.year.min())))
        pp.savefig(persistence.decay_figure({s: pd.read_csv(OUT / f"top{s * 100:.0f}_decay.csv") for s in (0.01, 0.05, 0.10)},
                                            len(load()["ids"])))
        bc = pd.read_csv(OUT / "churn_by_years_in_top10.csv", dtype={"years_in_top10": str})
        pp.savefig(persistence.churn_figure(pd.read_csv(OUT / "churn_by_year.csv"), bc,
                                            pd.read_csv(OUT / "churn_share_by_year.csv", dtype={"years_in_top10": str}), int(r.year.nunique()),
                                            int(bc.localities_with_any_case.iloc[0]),
                                            past=pd.read_csv(OUT / "past_share_by_year.csv", dtype={"years_before_in_top10": str})))
        pp.savefig(spread_maps.summary_figure(), dpi=450)
        fig, runs = spread_maps.groups_figure()
        runs.to_csv(OUT / "top10_runs.csv", index=False, float_format="%.4g")
        pp.savefig(fig, dpi=450)
        pp.savefig(spread_tests.plot(pd.read_csv(OUT / "spread_regression.csv"),
                                     pd.read_csv(OUT / "onset_by_neighbours.csv", dtype={"neighbour_cases_last_month": str}),
                                     pd.read_csv(OUT / "knox.csv").replace({"null": {"shuffle within mun": "shuffle within municipality"}}),
                                     None))
        r2 = pd.read_csv(OUT / "memory_r2.csv").within_r2.tolist()
        pp.savefig(memory_test.figure(pd.read_csv(OUT / "memory_regression.csv"),
                                      pd.read_csv(OUT / "memory_onsets.csv", dtype={"months_since_last_case": str}), r2))
    print("Wrote", OUT / "spread_report.pdf")


if __name__ == "__main__":
    main()
