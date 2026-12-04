#!/bin/bash
#SBATCH -J bridge_pert_full
#SBATCH -p ap005_hl
#SBATCH -N 1
#SBATCH -G 1
#SBATCH -c 12
#SBATCH -t 96:00:00
#SBATCH -o perturbed_full_%j.log
#SBATCH -e perturbed_full_%j.err

source "${CONDA_BASE:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-atombridge}"
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT"
python scripts/train.py --phase perturbed --epochs 30 --batch-size 2 --accumulate 8 \
  --perturbations 2 --initialize-from weights/native_full.pt --output weights/ranking.pt --save-every 1
