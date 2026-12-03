#!/bin/bash
# Pulls the case-lag model results from FASRC and rebuilds the app data.
# Needs a shared SSH session opened first (password + 2FA once):
#   ssh -M -S ~/.ssh/fasrc.sock -o ControlPersist=4h -fN USER@login.rc.fas.harvard.edu
# Skips the large *.RData fit. The in-sample predictions come from
#   INSAMPLE=1 TEST_YEAR=2024 OUT_DIR=.../locality_models_2km/caselags  Rscript predict_holdout.R
set -euo pipefail
sock="$HOME/.ssh/fasrc.sock"
[ -S "$sock" ] || { echo "No SSH session at $sock: open one first (see top of this script)."; exit 1; }
here="$(cd "$(dirname "$0")/.." && pwd)"
rel="results/locality_models_2km/caselags"

rsync -av -e "ssh -S $sock" --exclude='*.RData' "fasrc:pixelMalariaBrazil/$rel/" "$here/$rel/"

Rscript "$here/app/prepare_app_data.R" "Case-lag model=$here/$rel/insample_2024"
