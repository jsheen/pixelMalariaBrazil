#!/bin/bash
# Monthly zinb2 refit with the climate AR1 correlations fixed (FIX_RHO_INTERN), after the first fit (job 188194) crawled
# for ~3 h along a flat ridge in them. Fixed at the converged estimates of the original monthly fit
# (results/locality_models_2km_train2023/caselags/mining/All_theta_mode.rds: tmax 0.8816, ptot 2.0229, ONI 0.0785
# internal, i.e. rho 0.41, 0.77, 0.04), the same ones the weekly fits use (FIX_RHO), so every INLA fit shares them.
# Starts: size and alpha from the first zinb2 fit's last values, the climate precisions from the original fit (they
# trade off with the correlations), the locality effect from the first zinb2 fit.
# (List-valued variables are set inside --wrap: sbatch --export splits on commas.)
# Then: its 2005-2024 predictions, and the monthly neighbour run (cluster/neighbours) with the same fixed correlations.
#   cd ~/pixelMalariaBrazil && bash cluster/zinb2/resubmit_monthly_fixrho.sh
set -euo pipefail
cd "$HOME/pixelMalariaBrazil"
SEC=$HOME/pixelMalariaBrazil_secrets
R=$HOME/pixelMalariaBrazil/results
ACC="--account=mcastro_lab"
ENV='module purge; module load Miniforge3/26.9.4-fasrc01; eval "$(conda shell.bash hook)"; conda activate inla; export LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8'
RHO=0.8816,2.0229,0.0785
M=$R/locality_models_2km_train2023_zinb2; MM=$M/caselags/mining
N=$R/locality_models_2km_train2023_zinb2_nb10; NM=$N/caselags/mining

fit=$(sbatch --parsable -p hsph,sapphire $ACC -c 32 --mem=96G -t 0-12:00:00 -J inla_zinb2_monthly_fixrho -o logs/%x_%j.out -e logs/%x_%j.err \
  --export=ALL,MINING=1,CASE_LAGS=1,TRAIN_END_YEAR=2023,TOLERANCE=0.005,DATA_DIR=$SEC/twokm,OUT_DIR=$M,ALPHA_START=-0.1243 \
  --wrap "$ENV; export FIX_RHO_INTERN=$RHO START_THETA=0.4439,-0.1243,6.3420,4.5423,5.1666,-0.4912,0.2770; rm -f $MM/All_theta_mode.rds; cd cluster/zinb2 && Rscript --vanilla locality_models_zinb2.R All")
pred=$(sbatch --parsable -d afterok:$fit -p hsph,sapphire $ACC -c 4 --mem=48G -t 0-06:00:00 --array=2005-2024 \
  -J inla_zinb2_monthly_pred -o logs/%x_%A_%a.out -e logs/%x_%A_%a.err --export=ALL,DATA_DIR=$SEC/twokm,OUT_DIR=$MM,NB_ALPHAS=0 \
  --wrap "$ENV; export TEST_YEAR=\$SLURM_ARRAY_TASK_ID; [ \$TEST_YEAR -lt 2024 ] && export INSAMPLE=1; cd cluster/zinb2 && Rscript --vanilla predict_holdout_zinb2.R")
nb=$(sbatch --parsable -d afterok:$fit -p hsph,sapphire $ACC -c 32 --mem=96G -t 0-12:00:00 -J nb10_inla_monthly -o logs/%x_%j.out -e logs/%x_%j.err \
  --export=ALL,MINING=1,CASE_LAGS=1,TRAIN_END_YEAR=2023,START_FROM=All,TOLERANCE=0.005,DATA_DIR=$SEC/twokm,OUT_DIR=$N \
  --wrap "$ENV; export FIX_RHO_INTERN=$RHO; set -e; mkdir -p $NM; cp $MM/All_theta_mode.rds $NM/; cd cluster/neighbours; Rscript --vanilla locality_models_zinb2_nb.R All
  OUT_DIR=$NM TEST_YEAR=2024 NB_ALPHAS=0 Rscript --vanilla predict_holdout_zinb2_nb.R")
echo "fit $fit, predictions $pred, neighbour run $nb"
