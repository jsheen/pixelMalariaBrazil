#!/bin/bash
#SBATCH -J malaria_insample_monthly
#SBATCH -p hsph,sapphire
#SBATCH --account=mcastro_lab
#SBATCH -c 4
#SBATCH -t 0-06:00:00
#SBATCH --mem=48G
#SBATCH --array=2005-2023
#SBATCH -o logs/%x_%A_%a.out
#SBATCH -e logs/%x_%A_%a.err
# In-sample predictions of the monthly INLA hold-out fit (case lags + mining, trained on years <= 2023), one task per
# training year, for the state time series (dl/state_series_inla.py). predict_holdout.R with INSAMPLE=1 uses each
# year's own year effect; outputs go to OUT_DIR/insample_<year>/All_predictions.csv.gz (plus its targeting tables).
#   cd ~/pixelMalariaBrazil && sbatch cluster/run_insample_monthly.sh
module purge
module load Miniforge3/26.9.4-fasrc01
eval "$(conda shell.bash hook)"
conda activate inla
cd ~/pixelMalariaBrazil
export DATA_DIR=~/pixelMalariaBrazil_secrets/twokm
export OUT_DIR=~/pixelMalariaBrazil/results/locality_models_2km_train2023/caselags/mining
export TEST_YEAR=$SLURM_ARRAY_TASK_ID INSAMPLE=1 NB_ALPHAS=0
Rscript predict_holdout.R
