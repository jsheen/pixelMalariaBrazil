#!/bin/bash
#SBATCH -J malaria_inla_weekly
#SBATCH -p hsph,sapphire            # runs on whichever has free nodes first
#SBATCH --account=mcastro_lab
#SBATCH -c 16                       # INLA threads 8:2
#SBATCH -t 3-00:00:00               # the 3-day maximum on sapphire/shared
#SBATCH --mem=256G                  # the monthly fits used ~40 GB; weekly has 4.3x the rows
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
#SBATCH --mail-type=END,FAIL

# Weekly All-states INLA hold-out (case lags + mining): fit on epi years <= 2023, predict 2024.
#   cd ~/pixelMalariaBrazil/cluster/weekly && mkdir -p logs && sbatch run_weekly_inla.sh
#   PREDICT_ONLY=1 sbatch run_weekly_inla.sh      (redo only the predictions from an existing fit)
# Needs on the cluster: ~/pixelMalariaBrazil_secrets/twokm_weekly/{merged.csv.gz,mining_features.csv.gz}
# Afterwards: seff $SLURM_JOB_ID  for the memory and time actually used.

export LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

module purge
module load Miniforge3/26.9.4-fasrc01
eval "$(conda shell.bash hook)"
conda activate inla

echo "Node: $(hostname)  Start: $(date)"
if [ "${PREDICT_ONLY:-0}" != 1 ]; then
  Rscript --vanilla locality_models_weekly.R || { echo "Fit failed: $(date)"; exit 1; }
fi
Rscript --vanilla predict_holdout_weekly.R
status=$?
echo "Done: $(date)  (R exit status $status)"
exit $status
