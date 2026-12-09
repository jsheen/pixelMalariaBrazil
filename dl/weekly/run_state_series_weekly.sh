#!/bin/bash
#SBATCH -J malaria_dl_weekly_series
#SBATCH -p gpu,gpu_requeue
#SBATCH --account=mcastro_lab
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 0-04:00:00
#SBATCH --mem=64G
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
# Weekly transformer's state-level predictions for every year (dl/state_series.py --weekly): writes
# results/weekly/dl/train2023_mining/state_series.csv; the PDF is drawn locally with --plot-only.
#   cd ~/pixelMalariaBrazil && sbatch dl/weekly/run_state_series_weekly.sh
set -euo pipefail
module purge
module load Miniforge3/26.9.4-fasrc01
eval "$(conda shell.bash hook)"
conda activate malaria-dl
cd "$HOME/pixelMalariaBrazil"
python dl/state_series.py --weekly --run results/weekly/dl/train2023_mining
