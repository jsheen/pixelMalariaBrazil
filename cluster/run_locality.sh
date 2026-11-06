#!/bin/bash
#SBATCH -J malaria_inla
#SBATCH -p hsph,sapphire            # runs on whichever has free nodes first
#SBATCH --account=mcastro_lab       # lab account that is charged
#SBATCH -c 16                       # R script splits these into INLA threads 8:2
#SBATCH -t 2-00:00:00               # D-HH:MM:SS (3-day max on sapphire/shared)
#SBATCH --mem=96G                   # override for the All model: sbatch --mem=500G ...
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
#SBATCH --mail-type=END,FAIL

# Usage: sbatch run_locality.sh PA        (one state abbreviation, or All)

STATE=${1:?Give a state abbreviation, e.g. sbatch run_locality.sh PA}

export LANG=en_US.UTF-8             # state names have accents (Pará, Amazônas)
export LC_ALL=en_US.UTF-8
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# R + sf/spdep/INLA live in the conda environment "inla" (includes GDAL/PROJ/GEOS)
module purge
module load Miniforge3/26.9.4-fasrc01
eval "$(conda shell.bash hook)"
conda activate inla

echo "State: $STATE  Node: $(hostname)  Start: $(date)"
Rscript --vanilla locality_models.R "$STATE"
status=$?
echo "Done: $(date)  (R exit status $status)"
exit $status                        # so SLURM marks the job FAILED if R errored
