#!/bin/bash
#SBATCH -J bridge_pert
#SBATCH -p ap005_hl
#SBATCH -N 1
#SBATCH -G 1
#SBATCH -c 12
#SBATCH -t 24:00:00
#SBATCH -o perturbed_%j.log
#SBATCH -e perturbed_%j.err

source "${CONDA_BASE:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-atombridge}"
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT"
python scripts/train.py --phase perturbed --epochs 6 --perturbations 2 \
  --initialize-from weights/native_full.pt --output weights/ranking.pt
