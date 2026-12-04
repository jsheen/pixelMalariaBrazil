#!/bin/bash
# One monthly cycle: pull last month's inputs, count and nowcast cases, build the model data.
#   pipeline/run_month.sh 2025-03        (predicts March 2025 from data through February)
# Run after the data month has closed and ERA5-Land has published it (usually the first week).
# Mining is yearly: run pipeline/pull_mining.py --years YYYY separately when a new year is out.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
target="${1:?Usage: run_month.sh YYYY-MM (the month to predict)}"
y=${target%-*}; m=$((10#${target#*-}))
if [ "$m" -eq 1 ]; then data="$((y - 1))-12"; else data="$y-$(printf %02d $((m - 1)))"; fi
echo "== Predicting $target from data through $data"

python3 "$here/pull_era5.py"   --month "$data"
python3 "$here/pull_oni.py"    --month "$data"
python3 "$here/fetch_alerta.py" --month "$data"     # needs MAPBIOMAS_ALERTA_EMAIL / MAPBIOMAS_ALERTA_PASSWORD
python3 "$here/pull_alerta.py" --month "$data"
Rscript "$here/build_cases.R" "$data"
Rscript "$here/build_month.R" "$target"
echo "== Model data ready. Months between the history and $data must have been pulled earlier (re-run this for each)."
