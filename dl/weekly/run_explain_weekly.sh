#!/bin/bash
#SBATCH -J malaria_dl_weekly_explain
#SBATCH -p gpu,gpu_requeue
#SBATCH --account=mcastro_lab
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 0-06:00:00
#SBATCH --mem=64G
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
# Effects-tab summaries for the weekly transformer:  cd ~/pixelMalariaBrazil && sbatch dl/weekly/run_explain_weekly.sh
set -euo pipefail
module purge
module load Miniforge3/26.9.4-fasrc01
eval "$(conda shell.bash hook)"
conda activate malaria-dl
cd "$HOME/pixelMalariaBrazil"
python dl/weekly/explain_weekly.py --run results/weekly/dl/train2023_mining
