"""dl/weekly/bootstrap_weekly.py for the weekly INLA zinb2 + 4-week neighbours / transformer + neighbours pair
(dl/neighbours/zinb2_patch.py for INLA's zinb2 mean and likelihood). Same arguments; --out is required.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "weekly"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bootstrap_weekly as W  # noqa: E402  (sets bootstrap_compare's weekly setup)
from zinb2_patch import patch  # noqa: E402

if "--out" not in sys.argv:
    raise SystemExit("--out is required (keeps the old results)")
patch(W.B, Path(sys.argv[sys.argv.index("--inla") + 1]).parent)
W.B.main()
