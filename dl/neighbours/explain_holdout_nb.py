"""dl/explain_holdout.py for a transformer + neighbours run: the neighbour inputs form their own group,
"Cases nearby (within 10 km)", so their effect shows in the "why this locality" panel and the Effects tab.
    python dl/neighbours/explain_holdout_nb.py --run results/dl/train2023_mining_nb10
Imports explain_holdout and adds the group and its two inputs; everything else is unchanged.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import explain_holdout as E  # noqa: E402

E.GROUPS["neighbours"] = ("Cases nearby (within 10 km)", ["nb10_log_lag1", "nb10_change"], None, None)
E.VARS += [("nb10_log_lag1", "Cases in localities within 10 km, last month: log(1 + cases)", "Cases nearby (within 10 km)", "log(1 + cases), standardized"),
           ("nb10_change", "Their change from the month before (log scale)", "Cases nearby (within 10 km)", "standardized")]

if __name__ == "__main__":
    E.main()
