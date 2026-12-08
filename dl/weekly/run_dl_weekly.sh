#!/bin/bash
#SBATCH -J malaria_dl_weekly
#SBATCH -p gpu,gpu_requeue          # whichever has a free GPU first
#SBATCH --account=mcastro_lab
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 0-16:00:00               # the monthly run took ~16 s an epoch; weekly has ~4x the targets and 4x the tokens
#SBATCH --mem=64G
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
# Weekly transformer hold-out with mining (weekly copy of `MINING=1 sbatch dl/run_dl.sh`): builds the weekly panel
# (if needed), trains on epi years <= TRAIN_END, predicts TRAIN_END + 1.
#   cd ~/pixelMalariaBrazil && mkdir -p logs && sbatch dl/weekly/run_dl_weekly.sh
#   EXTRA="--window 52" sbatch dl/weekly/run_dl_weekly.sh           (any train_weekly.py options)
# Needs: ~/pixelMalariaBrazil_secrets/twokm_weekly/{merged.csv.gz,mining_features.csv.gz}; conda env "malaria-dl".
set -euo pipefail
TRAIN_END=${TRAIN_END:-2023}
SECRETS=$HOME/pixelMalariaBrazil_secrets
PANEL=$SECRETS/dl/panel_weekly_train${TRAIN_END}_mining.npz
OUT=$HOME/pixelMalariaBrazil/results/weekly/dl/train${TRAIN_END}_mining

module purge
module load Miniforge3/26.9.4-fasrc01
eval "$(conda shell.bash hook)"
conda activate malaria-dl

echo "Node: $(hostname)  GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)  Start: $(date)"
cd "$HOME/pixelMalariaBrazil"
[ -f "$PANEL" ] || python dl/weekly/prepare_weekly.py --train-end "$TRAIN_END" --mining --out "$PANEL"
python dl/weekly/train_weekly.py --panel "$PANEL" --out "$OUT" ${EXTRA:-}
echo "Done: $(date)"
