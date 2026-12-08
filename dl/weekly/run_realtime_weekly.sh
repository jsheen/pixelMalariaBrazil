#!/bin/bash
#SBATCH -J malaria_dl_weekly_realtime
#SBATCH -p gpu,gpu_requeue
#SBATCH --account=mcastro_lab
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 0-08:00:00
#SBATCH --mem=64G
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
# Weekly transformer re-run on the inputs as known on each plan day, then the nowcast draws (needs
# ~/pixelMalariaBrazil_secrets/realtime_weekly from app/weekly/prepare_realtime_weekly.R and
# pipeline/weekly/mining_realtime_lookback.py):   cd ~/pixelMalariaBrazil && sbatch dl/weekly/run_realtime_weekly.sh
#   DRAWS_ONLY=1 skips the first step
set -euo pipefail
module purge
module load Miniforge3/26.9.4-fasrc01
eval "$(conda shell.bash hook)"
conda activate malaria-dl
cd "$HOME/pixelMalariaBrazil"
[ -n "${DRAWS_ONLY:-}" ] || python dl/weekly/predict_realtime_weekly.py --run results/weekly/dl/train2023_mining
python dl/weekly/nowcast_draws_weekly.py --inla results/weekly/holdout_2km/train2023_fixrho/holdout_2024 --run results/weekly/dl/train2023_mining
