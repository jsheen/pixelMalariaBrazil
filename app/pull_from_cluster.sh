#!/bin/bash
# Pulls the 2024 hold-out results from FASRC and rebuilds the app data.
# Needs a shared SSH session opened first (password + 2FA once):
#   ssh -M -S ~/.ssh/fasrc.sock -o ControlPersist=12h -fN USER@login.rc.fas.harvard.edu
# Model runs on the page (both fitted to 2004-2023, predicting 2024 out of sample):
#   1. INLA case-lag fit:  CASE_LAGS=1 TRAIN_END_YEAR=2023 OUT_DIR=.../locality_models_2km_train2023 sbatch run_locality.sh All
#                          then TEST_YEAR=2024 OUT_DIR=.../locality_models_2km_train2023/caselags Rscript predict_holdout.R
#   2. Transformer:        sbatch dl/run_dl.sh   (results/dl/train2023)
#   3, 4. The same with the mining inputs (docs/mining_ablation.md): MINING=1 for both (INLA in caselags/mining,
#      the transformer in results/dl/train2023_mining). The page's "Mining in the models" switch picks a pair; the
#      public page has only the pair with mining.
# Skips the large *.RData fit. Copies the transformer weights (small) and its panel (to the local secrets folder,
# as it holds case counts), so dl/predict_realtime.py can re-run the transformer on real-time inputs.
set -euo pipefail
sock="$HOME/.ssh/fasrc.sock"
[ -S "$sock" ] || { echo "No SSH session at $sock: open one first (see top of this script)."; exit 1; }
here="$(cd "$(dirname "$0")/.." && pwd)"
inla="results/holdout_2km/train2023/caselags"
dl="results/dl/train2023"
inlam="$inla/mining"
dlm="results/dl/train2023_mining"
rtd="$HOME/pixelMalariaBrazil_secrets/realtime"

mkdir -p "$here/$inla" "$here/$dl"
rsync -av -e "ssh -S $sock" --exclude='*.RData' \
  "fasrc:pixelMalariaBrazil/results/locality_models_2km_train2023/caselags/" "$here/$inla/"
rsync -av -e "ssh -S $sock" "fasrc:pixelMalariaBrazil/$dl/" "$here/$dl/"
rsync -av -e "ssh -S $sock" "fasrc:pixelMalariaBrazil/$dlm/" "$here/$dlm/"
mkdir -p "$HOME/pixelMalariaBrazil_secrets/dl"
rsync -av -e "ssh -S $sock" "fasrc:pixelMalariaBrazil_secrets/dl/panel_train2023*.npz" "fasrc:pixelMalariaBrazil_secrets/dl/panel_train2023*.json" \
  "$HOME/pixelMalariaBrazil_secrets/dl/"

Rscript "$here/app/prepare_app_data.R" \
  "INLA case lags (fit to 2023)=$here/$inla/holdout_2024" \
  "Transformer (fit to 2023)=$here/$dl/holdout_2024" \
  "INLA case lags + mining (fit to 2023)=$here/$inlam/holdout_2024" \
  "Transformer + mining (fit to 2023)=$here/$dlm/holdout_2024"
Rscript "$here/app/prepare_realtime_data.R"
FIT_DIR="$here/$inlam" Rscript "$here/app/prepare_realtime_data.R"       # -> realtime_mining.js
Rscript "$here/app/prepare_area_data.R"
for run in "$dl" "$dlm"; do                                              # the mining run writes *_mining.js
  conda run -n malaria-dl python "$here/dl/predict_realtime.py" --run "$here/$run" --inputs "$rtd/transformer_inputs_2024.csv.gz"
  conda run -n malaria-dl python "$here/dl/explain_holdout.py" --run "$here/$run"
done
conda run -n malaria-dl python "$here/dl/compare.py" --inla "$here/$inla/holdout_2024" --dl "$here/$dl/holdout_2024"
for pair in "$inla:$dl:" "$inlam:$dlm:_mining"; do
  IFS=: read -r i d s <<< "$pair"
  conda run -n malaria-dl python "$here/dl/bootstrap_compare.py" --inla "$here/$i/holdout_2024" --dl "$here/$d/holdout_2024"
  conda run -n malaria-dl python "$here/dl/bootstrap_compare.py" --inla "$here/$i/holdout_2024" \
    --realtime "$rtd/inla_realtime_2024$s.csv.gz" --dl-realtime "$here/$d/realtime_2024/All_predictions.csv.gz"
  conda run -n malaria-dl python "$here/dl/nowcast_draws.py" --inla "$here/$i/holdout_2024" --run "$here/$d"
done
conda run -n malaria-dl python "$here/dl/compare_mining.py"                # with vs without mining
Rscript "$here/app/prepare_compare_data.R" "$here/results/dl"
