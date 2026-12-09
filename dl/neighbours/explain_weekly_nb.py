"""dl/weekly/explain_weekly.py for the weekly transformer + 4-week neighbours run: the neighbour inputs form their own
group, "Cases nearby (within 10 km)", as dl/neighbours/explain_holdout_nb.py does for the monthly run.
    python dl/neighbours/explain_weekly_nb.py --run results/weekly/dl/train2023_mining_nb10_4wk
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "weekly"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import explain_weekly as E  # noqa: E402

E.GROUPS["neighbours"] = ("Cases nearby (within 10 km)", ["nb10_log_lag1", "nb10_change"], None, None)
E.VARS += [("nb10_log_lag1", "Cases in localities within 10 km, last 4 weeks: log(1 + cases)", "Cases nearby (within 10 km)", "standardized"),
           ("nb10_change", "Their change from the 4 weeks before (log scale)", "Cases nearby (within 10 km)", "standardized")]

if __name__ == "__main__":
    E.main()
