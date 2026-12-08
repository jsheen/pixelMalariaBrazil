#!/bin/bash
#SBATCH -J malaria_weekly_contrib
#SBATCH -p hsph,sapphire
#SBATCH --account=mcastro_lab
#SBATCH -c 4
#SBATCH -t 0-03:00:00
#SBATCH --mem=96G
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
# Per-term contributions of the weekly INLA hold-out predictions (contrib_holdout_weekly.R):
#   cd ~/pixelMalariaBrazil && OUT_DIR=results/weekly/holdout_2km/train2023_fixrho sbatch cluster/weekly/run_contrib_weekly.sh
set -euo pipefail
module purge
module load Miniforge3/26.9.4-fasrc01
eval "$(conda shell.bash hook)"
conda activate inla
export OUT_DIR=${OUT_DIR:-$HOME/pixelMalariaBrazil/results/weekly/holdout_2km/train2023_fixrho}
cd "$HOME/pixelMalariaBrazil/cluster/weekly"
Rscript --vanilla contrib_holdout_weekly.R
