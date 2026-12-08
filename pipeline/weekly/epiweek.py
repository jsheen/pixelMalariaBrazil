"""Weekly helpers for the scripts in pipeline/weekly/: config, epi weeks, week folders.

Weeks are Brazilian epidemiological weeks (semana epidemiológica, as in SIVEP's SEM_NOTI): Sunday to Saturday;
week 1 of epi year Y is the week holding 4 January (so it has at least 4 days in Y). Written YYYY-Www, e.g.
2025-W07. A global week index counts weeks from WEEK_REF (Sunday 2 January 2000). The monthly helpers in
pipeline/common.py (locality buffers, Earth Engine) are reused unchanged.
"""
import datetime as dt
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))                     # pipeline/common.py
import common                                            # noqa: E402
from common import ee_init, localities, require          # noqa: E402,F401

WEEK_REF = dt.date(2000, 1, 2)                           # a Sunday: global week index 0


def load_config(path=None):
    """pipeline/weekly/config.yml (or WEEKLY_PIPELINE_CONFIG)."""
    return common.load_config(path or os.environ.get("WEEKLY_PIPELINE_CONFIG") or HERE / "config.yml")


def epi_year_start(y):
    """Sunday that starts epi week 1 of epi year y (the week holding 4 January)."""
    j4 = dt.date(y, 1, 4)
    return j4 - dt.timedelta(days=(j4.weekday() + 1) % 7)


def weeks_in_year(y):
    return (epi_year_start(y + 1) - epi_year_start(y)).days // 7      # 52 or 53


def week_start(y, w):
    return epi_year_start(y) + dt.timedelta(weeks=w - 1)


def epiweek(d):
    """date -> (epi year, epi week)."""
    y = d.year + (d >= epi_year_start(d.year + 1)) - (d < epi_year_start(d.year))
    return y, (d - epi_year_start(y)).days // 7 + 1


def week_index(y, w):
    return (week_start(y, w) - WEEK_REF).days // 7


def week_from_index(i):
    return epiweek(WEEK_REF + dt.timedelta(weeks=int(i)))


def week_label(y, w):
    return f"{y:04d}-W{w:02d}"


def parse_week(s):
    m = re.fullmatch(r"(\d{4})-W(\d{2})", s)
    if not m or not 1 <= int(m.group(2)) <= weeks_in_year(int(m.group(1))):
        raise SystemExit(f"Week must look like 2025-W07 (epi year and week), got {s!r}")
    return int(m.group(1)), int(m.group(2))


def week_dir(cfg, y, w):
    d = Path(cfg["out_dir"]) / week_label(y, w)
    d.mkdir(parents=True, exist_ok=True)
    return d


def history_dir(cfg):
    d = Path(cfg["history_pulls"])
    d.mkdir(parents=True, exist_ok=True)
    return d


def buffers(ee, cfg, part, error=None):
    """FeatureCollection of circular buffers for a slice of localities()."""
    r = cfg["buffer_km"] * 1000
    return ee.FeatureCollection([
        ee.Feature(ee.Geometry.Point([float(x), float(y)]).buffer(r, error) if error else
                   ee.Geometry.Point([float(x), float(y)]).buffer(r), {"unique_id": u})
        for u, x, y in zip(part["unique_id"], part["lon"], part["lat"])])
