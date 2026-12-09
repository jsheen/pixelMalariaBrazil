#!/bin/bash
# Monthly and weekly INLA refits with family zeroinflatednbinomial2 (cluster/zinb2/*_zinb2.R), then their
# predictions: 2024 hold-out plus in sample 2005-2023, for the state series (dl/state_series_inla.py).
# The zinb0 results are untouched; these go to *_zinb2 folders. Starts from the zinb0 fits' modes.
#   cd ~/pixelMalariaBrazil && bash cluster/zinb2/submit_zinb2.sh
set -euo pipefail
cd "$HOME/pixelMalariaBrazil"
mkdir -p logs
R=$HOME/pixelMalariaBrazil/results
M_OLD=$R/locality_models_2km_train2023/caselags/mining
M_NEW=$R/locality_models_2km_train2023_zinb2              # the fit writes to $M_NEW/caselags/mining/
W_NEW=$R/weekly/holdout_2km/train2023_fixrho_zinb2
mkdir -p "$M_NEW/caselags/mining" "$W_NEW"
cp -n "$M_OLD/All_theta_mode.rds" "$M_NEW/caselags/mining/"   # START_FROM=All reads it there
ENV='module purge; module load Miniforge3/26.9.4-fasrc01; eval "$(conda shell.bash hook)"; conda activate inla; export LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8'

mfit=$(sbatch --parsable -p hsph,sapphire --account=mcastro_lab -c 32 --mem=96G -t 0-12:00:00 -J inla_zinb2_monthly \
  -o logs/%x_%j.out -e logs/%x_%j.err \
  --export=ALL,MINING=1,CASE_LAGS=1,TRAIN_END_YEAR=2023,START_FROM=All,TOLERANCE=0.005,DATA_DIR=$HOME/pixelMalariaBrazil_secrets/twokm,OUT_DIR=$M_NEW \
  --wrap "$ENV; cd cluster/zinb2 && Rscript --vanilla locality_models_zinb2.R All")
sbatch --parsable -d afterok:$mfit -p hsph,sapphire --account=mcastro_lab -c 4 --mem=48G -t 0-06:00:00 --array=2005-2024 \
  -J inla_zinb2_monthly_pred -o logs/%x_%A_%a.out -e logs/%x_%A_%a.err \
  --export=ALL,DATA_DIR=$HOME/pixelMalariaBrazil_secrets/twokm,OUT_DIR=$M_NEW/caselags/mining,NB_ALPHAS=0 \
  --wrap "$ENV; export TEST_YEAR=\$SLURM_ARRAY_TASK_ID; [ \$TEST_YEAR -lt 2024 ] && export INSAMPLE=1; cd cluster/zinb2 && Rscript --vanilla predict_holdout_zinb2.R"

wfit=$(sbatch --parsable -p hsph,sapphire --account=mcastro_lab -c 16 --mem=256G -t 1-00:00:00 -J inla_zinb2_weekly \
  -o logs/%x_%j.out -e logs/%x_%j.err \
  --export=ALL,OUT_DIR=$W_NEW,FIX_RHO=$M_OLD,START_RDS=$M_OLD/All_theta_mode.rds,OMP_NUM_THREADS=16 \
  --wrap "$ENV; cd cluster/zinb2 && Rscript --vanilla locality_models_weekly_zinb2.R")
sbatch --parsable -d afterok:$wfit -p hsph,sapphire --account=mcastro_lab -c 4 --mem=96G -t 0-04:00:00 --array=2005-2024 \
  -J inla_zinb2_weekly_pred -o logs/%x_%A_%a.out -e logs/%x_%A_%a.err --export=ALL,OUT_DIR=$W_NEW \
  --wrap "$ENV; export TEST_YEAR=\$SLURM_ARRAY_TASK_ID; cd cluster/zinb2; if [ \$TEST_YEAR -lt 2024 ]; then Rscript --vanilla predict_insample_weekly_zinb2.R; else Rscript --vanilla predict_holdout_weekly_zinb2.R; fi"
echo "monthly fit $mfit, weekly fit $wfit"
