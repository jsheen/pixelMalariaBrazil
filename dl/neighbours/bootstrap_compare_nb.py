"""dl/bootstrap_compare.py for the page's INLA zinb2 + neighbours / transformer + neighbours pair (zinb2_patch).
Same arguments; --out is required (results/page/compare_monthly/bootstrap_[realtime_]2024_mining.csv, the names
app/prepare_compare_data.R reads for the pair with mining).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bootstrap_compare as B  # noqa: E402
from zinb2_patch import patch  # noqa: E402

if "--out" not in sys.argv:
    raise SystemExit("--out is required (keeps the old results)")
patch(B, Path(sys.argv[sys.argv.index("--inla") + 1]).parent)
B.main()
