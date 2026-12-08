#!/bin/bash
# One weekly cycle: pull last epi week's inputs, count and nowcast cases, build the model data.
#   pipeline/weekly/run_week.sh 2025-W08        (predicts epi week 8 of 2025 from data through week 7)
# Run once the data week (Sunday-Saturday) has closed; climate is taken from the week before it (ERA5-Land lag).
# Weekly copy of pipeline/run_month.sh; settings in pipeline/weekly/config.yml.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
target="${1:?Usage: run_week.sh YYYY-Www (the epi week to predict)}"
read -r data oni_month clim < <(cd "$here" && python3 -c "
from epiweek import parse_week, week_index, week_from_index, week_label, week_start
import datetime as dt
t = week_index(*parse_week('$target'))
wed = week_start(*week_from_index(t)) + dt.timedelta(days=3)      # target week's Wednesday fixes its ONI month
m = wed.year * 12 + wed.month - 2                                  # ONI_lag1 = the month before
print(week_label(*week_from_index(t - 1)), f'{m // 12}-{m % 12 + 1:02d}', week_label(*week_from_index(t - 2)))")
echo "== Predicting $target from data through $data"

python3 "$here/pull_era5.py"    --week "$clim"      # climate two weeks back (ERA5-Land lag)
python3 "$here/pull_oni.py"     --month "$oni_month"
python3 "$here/fetch_alerta.py" --week "$data"     # needs MAPBIOMAS_ALERTA_EMAIL / MAPBIOMAS_ALERTA_PASSWORD
python3 "$here/pull_alerta.py"  --week "$data"
Rscript "$here/build_cases.R" "$data"
Rscript "$here/build_week.R" "$target"
echo "== Model data ready. Weeks between the history and $data must have been pulled earlier (re-run this for each)."
