#!/bin/bash
# Weekly runs with 4-week neighbour windows (cases within 10 km over the last 4 weeks, and the change from the 4 weeks
# before), which replaced the 1-week weekly versions (deleted):
#   transformer + mining + neighbours  -> results/weekly/dl/train2023_mining_nb10_4wk
#   INLA zinb2 + mining + neighbours   -> results/weekly/holdout_2km/train2023_fixrho_zinb2_nb10_4wk
# The INLA fit starts from the weekly zinb2 fit's mode and keeps the same fixed climate correlations (FIX_RHO).
#   cd ~/pixelMalariaBrazil && bash cluster/neighbours/submit_nb10_4wk.sh
set -euo pipefail
cd "$HOME/pixelMalariaBrazil"
SEC=$HOME/pixelMalariaBrazil_secrets
R=$HOME/pixelMalariaBrazil/results
ACC="--account=mcastro_lab"
CONDA='module purge; module load Miniforge3/26.9.4-fasrc01; eval "$(conda shell.bash hook)"; export LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8'
NBF=$SEC/twokm_weekly/neighbour_features_10km_4wk.csv.gz
PANEL=$SEC/dl/panel_weekly_train2023_mining_nb10_4wk.npz

feat=$(sbatch --parsable -p hsph,sapphire $ACC -c 4 --mem=64G -t 0-02:00:00 -J nb10_4wk_features -o logs/%x_%j.out -e logs/%x_%j.err \
  --wrap "$CONDA; conda activate malaria-dl; python pipeline/neighbours/neighbour_features.py --weekly")
dlw=$(sbatch --parsable -d afterok:$feat -p gpu,gpu_requeue $ACC --gres=gpu:1 -c 8 --mem=64G -t 0-16:00:00 -J nb10_4wk_dl_weekly \
  -o logs/%x_%j.out -e logs/%x_%j.err --wrap "$CONDA; conda activate malaria-dl; set -e
  python dl/neighbours/prepare_weekly_nb.py --train-end 2023 --mining --nb-file $NBF --out $PANEL
  python dl/weekly/train_weekly.py --panel $PANEL --out $R/weekly/dl/train2023_mining_nb10_4wk")
W=$R/weekly/holdout_2km/train2023_fixrho_zinb2_nb10_4wk
iw=$(sbatch --parsable -d afterok:$feat -p hsph,sapphire $ACC -c 16 --mem=256G -t 1-00:00:00 -J nb10_4wk_inla_weekly \
  -o logs/%x_%j.out -e logs/%x_%j.err \
  --export=ALL,OUT_DIR=$W,FIX_RHO=$R/locality_models_2km_train2023/caselags/mining,START_RDS=$R/weekly/holdout_2km/train2023_fixrho_zinb2/All_theta_mode.rds,OMP_NUM_THREADS=16 \
  --wrap "$CONDA; conda activate inla; set -e; mkdir -p $W; cd cluster/neighbours
  Rscript --vanilla locality_models_weekly_zinb2_nb4wk.R
  TEST_YEAR=2024 Rscript --vanilla predict_holdout_weekly_zinb2_nb4wk.R")
echo "features $feat | transformer weekly $dlw | INLA weekly $iw"
