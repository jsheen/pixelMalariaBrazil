"""The public builds (app/build_public.py, app/weekly/build_public_weekly.py) for the pages with the neighbour inputs:
INLA's neighbour terms are merged into the "case history and mining nearby" sum along with the case and mining terms,
since each term's contribution is its coefficient times log(1 + cases nearby), which would give the nearby counts back.
(The transformer's "Cases nearby" effect is kept, like its case-history effects: it isn't a function of the counts alone.)
    python app/neighbours/build_public_nb.py [--out DIR]            # monthly
    python app/neighbours/build_public_nb.py --weekly [--out DIR]   # weekly (the base script's own arguments)
"""
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP)); sys.path.insert(0, str(APP / "weekly"))
import build_public as B  # noqa: E402

B.MINE_TERMS.extend(["c_z_nb10_log_lag1", "c_z_nb10_change"])        # in place: the weekly script imports this list
weekly = "--weekly" in sys.argv
if weekly:
    sys.argv.remove("--weekly")
    import build_public_weekly as BW  # noqa: E402
    BW.main()
else:
    B.main()
