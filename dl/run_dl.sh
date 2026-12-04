#!/bin/bash
#SBATCH -J malaria_dl
#SBATCH -p gpu,gpu_requeue          # whichever has a free GPU first
#SBATCH --account=mcastro_lab
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 0-08:00:00
#SBATCH --mem=48G
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Transformer hold-out on FASRC: builds the panel (if needed), trains on <= TRAIN_END, predicts TRAIN_END + 1.
#   cd ~/pixelMalariaBrazil && sbatch dl/run_dl.sh                 (TRAIN_END=2023 by default)
#   TRAIN_END=2022 sbatch dl/run_dl.sh                              (other hold-out years)
#   EXTRA="--d 128 --layers 4" sbatch dl/run_dl.sh                  (any train.py options)
#   MINING=1 sbatch dl/run_dl.sh                                    (with the mining inputs -> results/dl/train2023_mining)
# Environment: conda env "malaria-dl" (dl/environment.yml).
set -euo pipefail
TRAIN_END=${TRAIN_END:-2023}
SECRETS=$HOME/pixelMalariaBrazil_secrets
MINING=${MINING:-0}
if [ "$MINING" = 1 ]; then SUF=_mining; TAG=${TAG:-mining}; MFLAG=--mining; else SUF=; MFLAG=; fi
PANEL=$SECRETS/dl/panel_train${TRAIN_END}${SUF}.npz
OUT=$HOME/pixelMalariaBrazil/results/dl/train${TRAIN_END}${TAG:+_$TAG}

module purge
module load Miniforge3/26.9.4-fasrc01
eval "$(conda shell.bash hook)"
conda activate malaria-dl

echo "Node: $(hostname)  GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)  Start: $(date)"
cd "$HOME/pixelMalariaBrazil"
[ -f "$PANEL" ] || python dl/prepare.py --data "$SECRETS/twokm/merged.csv" --dropped "$SECRETS/dropped_localities_coords.csv" \
                     --train-end "$TRAIN_END" --out "$PANEL" $MFLAG
python dl/train.py --panel "$PANEL" --out "$OUT" ${EXTRA:-}
echo "Done: $(date)"
