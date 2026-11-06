#!/bin/bash
#SBATCH -J malaria_inla
#SBATCH -p hsph,sapphire            # runs on whichever has free nodes first
#SBATCH --account=mcastro_lab       # lab account that is charged
#SBATCH -c 6                        # matches num.threads = "1:6" in the R script
#SBATCH -t 2-00:00:00               # D-HH:MM:SS (3-day max on sapphire/shared)
#SBATCH --mem=64G                   # override for the All model: sbatch --mem=300G ...
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
#SBATCH --mail-type=END,FAIL

# Usage: sbatch run_locality.sh PA        (one state abbreviation, or All)

STATE=${1:?Give a state abbreviation, e.g. sbatch run_locality.sh PA}

export LANG=en_US.UTF-8             # state names have accents (Pará, Amazônas)
export LC_ALL=en_US.UTF-8
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

module load R/4.4.3-fasrc01         # check `module avail R` and use the same version you installed packages with
module load gcc gdal geos proj udunits   # needed by sf; check `module avail gdal` etc.

export R_LIBS_USER=$HOME/apps/R/4.4.3

echo "State: $STATE  Node: $(hostname)  Start: $(date)"
Rscript --vanilla locality_models.R "$STATE"
echo "Done: $(date)"
