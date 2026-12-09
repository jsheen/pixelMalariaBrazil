#!/bin/bash
# Monthly runs with the two neighbour inputs (cases within 10 km last month, and their change), each scored on 2024:
#   transformer + mining + neighbours   -> results/dl/train2023_mining_nb10
#   INLA zinb2 + mining + neighbours    -> results/locality_models_2km_train2023_zinb2_nb10/caselags/mining
# Weekly runs (4-week windows): submit_nb10_4wk.sh. (The 1-week weekly versions this script first ran were deleted.)
# The monthly INLA run was resubmitted by cluster/zinb2/resubmit_monthly_fixrho.sh with fixed climate correlations.
# Step 1 builds the inputs (pipeline/neighbours/neighbour_features.py; needs SECRETS/neighbour_pairs_10km.csv from
# neighbour_pairs.py, run locally). The INLA run waits for the zinb2 fit (cluster/zinb2) and starts from its mode;
# give its job id as ZINB2_MONTHLY if it is still queued or running. Nothing existing is overwritten.
#   cd ~/pixelMalariaBrazil && ZINB2_MONTHLY=<job id> bash cluster/neighbours/submit_nb10.sh
set -euo pipefail
cd "$HOME/pixelMalariaBrazil"
mkdir -p logs
SEC=$HOME/pixelMalariaBrazil_secrets
R=$HOME/pixelMalariaBrazil/results
ACC="--account=mcastro_lab"
CONDA='module purge; module load Miniforge3/26.9.4-fasrc01; eval "$(conda shell.bash hook)"; export LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8'
dep() { local d="afterok:$1"; for j in "${@:2}"; do [ -n "$j" ] && squeue -h -j "$j" 2>/dev/null | grep -q . && d="$d:$j"; done; echo "$d"; }

feat=$(sbatch --parsable -p hsph,sapphire $ACC -c 4 --mem=64G -t 0-02:00:00 -J nb10_features -o logs/%x_%j.out -e logs/%x_%j.err \
  --wrap "$CONDA; conda activate malaria-dl; python pipeline/neighbours/neighbour_features.py")

dlm=$(sbatch --parsable -d afterok:$feat -p gpu,gpu_requeue $ACC --gres=gpu:1 -c 8 --mem=48G -t 0-08:00:00 -J nb10_dl_monthly \
  -o logs/%x_%j.out -e logs/%x_%j.err --wrap "$CONDA; conda activate malaria-dl; set -e
  python dl/neighbours/prepare_nb.py --data $SEC/twokm/merged.csv --dropped $SEC/dropped_localities_coords.csv --train-end 2023 --mining
  python dl/train.py --panel $SEC/dl/panel_train2023_mining_nb10.npz --out $R/dl/train2023_mining_nb10")

M_BASE=$R/locality_models_2km_train2023_zinb2_nb10; M=$M_BASE/caselags/mining
im=$(sbatch --parsable -d "$(dep $feat ${ZINB2_MONTHLY:-})" -p hsph,sapphire $ACC -c 32 --mem=96G -t 0-12:00:00 -J nb10_inla_monthly \
  -o logs/%x_%j.out -e logs/%x_%j.err \
  --export=ALL,MINING=1,CASE_LAGS=1,TRAIN_END_YEAR=2023,START_FROM=All,TOLERANCE=0.005,DATA_DIR=$SEC/twokm,OUT_DIR=$M_BASE \
  --wrap "$CONDA; conda activate inla; set -e; mkdir -p $M
  cp $R/locality_models_2km_train2023_zinb2/caselags/mining/All_theta_mode.rds $M/     # start from the zinb2 fit
  cd cluster/neighbours; Rscript --vanilla locality_models_zinb2_nb.R All
  OUT_DIR=$M TEST_YEAR=2024 NB_ALPHAS=0 Rscript --vanilla predict_holdout_zinb2_nb.R")

echo "features $feat | transformer monthly $dlm | INLA monthly $im"
