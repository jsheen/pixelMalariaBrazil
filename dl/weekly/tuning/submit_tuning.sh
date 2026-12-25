#!/bin/bash
#SBATCH -J malaria_tune_weekly
#SBATCH -p gpu,gpu_requeue          # whichever has a free GPU first
#SBATCH --account=mcastro_lab
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 0-08:00:00               # the current setting took ~13 min; larger or slower-learning ones take longer
#SBATCH --array=0-59                # 20 settings of configs.json x 3 seeds, independent: all at once if GPUs are free
#SBATCH --requeue
#SBATCH -o logs/%x_%A_%a.out
#SBATCH -e logs/%x_%A_%a.err
# Random search for the weekly transformer (2023 only; see tune_weekly.py). A finished run is skipped if submitted again.
#   cd ~/pixelMalariaBrazil && mkdir -p logs && sbatch dl/weekly/tuning/submit_tuning.sh
# Then: python dl/weekly/tuning/compare_tuning.py
set -eo pipefail
module purge
module load Miniforge3/26.9.4-fasrc01
eval "$(conda shell.bash hook)"
conda activate malaria-dl
cd "$HOME/pixelMalariaBrazil"
echo "Node: $(hostname)  GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)  Start: $(date)"
python dl/weekly/tuning/tune_weekly.py --panel "$HOME/pixelMalariaBrazil_secrets/dl/panel_weekly_train2023_mining_nb10_4wk.npz" \
  --config $((SLURM_ARRAY_TASK_ID % 20)) --seed $((324 + SLURM_ARRAY_TASK_ID / 20))
echo "Done: $(date)"
