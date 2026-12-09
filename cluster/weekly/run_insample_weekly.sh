#!/bin/bash
#SBATCH -J malaria_insample_weekly
#SBATCH -p hsph,sapphire
#SBATCH --account=mcastro_lab
#SBATCH -c 4
#SBATCH -t 0-04:00:00
#SBATCH --mem=96G
#SBATCH --array=2005-2023
#SBATCH -o logs/%x_%A_%a.out
#SBATCH -e logs/%x_%A_%a.err
# In-sample predictions of the weekly INLA fit, one task per training epi year (predict_insample_weekly.R):
#   cd ~/pixelMalariaBrazil && sbatch cluster/weekly/run_insample_weekly.sh
set -euo pipefail
module purge
module load Miniforge3/26.9.4-fasrc01
eval "$(conda shell.bash hook)"
conda activate inla
export OUT_DIR=${OUT_DIR:-$HOME/pixelMalariaBrazil/results/weekly/holdout_2km/train2023_fixrho}
export TEST_YEAR=$SLURM_ARRAY_TASK_ID
cd "$HOME/pixelMalariaBrazil/cluster/weekly"
Rscript --vanilla predict_insample_weekly.R
