#!/bin/bash
#SBATCH -J explain_rt_dlw
#SBATCH -p gpu,gpu_requeue          # whichever has a free GPU first
#SBATCH --account=mcastro_lab
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 0-02:00:00
#SBATCH --mem=48G
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
# The weekly transformer's "why this locality" breakdown on the inputs as known on each plan day, for the Aliado page
# (app/assistant/explain_realtime_dl.py). Too big for a laptop: the weekly panel is 1.7 GB.
#   cd ~/pixelMalariaBrazil && sbatch cluster/assistant/explain_realtime_dl_weekly.sh
# Needs, from the laptop: app/assistant/explain_realtime_dl.py and ~/pixelMalariaBrazil_secrets/realtime_weekly/
# (the real-time inputs). Writes ~/pixelMalariaBrazil_secrets/realtime_weekly/explain_realtime_dl_weekly.npz; on the
# laptop: python app/assistant/explain_realtime_dl.py --weekly --run x --from-npz <that file>
set -euo pipefail
module purge
module load Miniforge3/26.9.4-fasrc01
eval "$(conda shell.bash hook)"
conda activate malaria-dl
echo "Node: $(hostname)  Start: $(date)"
cd "$HOME/pixelMalariaBrazil"
python app/assistant/explain_realtime_dl.py --weekly --run results/weekly/dl/train2023_mining_nb10_4wk \
  --npz "$HOME/pixelMalariaBrazil_secrets/realtime_weekly/explain_realtime_dl_weekly.npz"
echo "Done: $(date)"
