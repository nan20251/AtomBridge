#!/bin/bash
#SBATCH -J bridge_native
#SBATCH -p ap005_hl
#SBATCH -N 1
#SBATCH -G 1
#SBATCH -c 12
#SBATCH -t 48:00:00
#SBATCH -o native_%j.log
#SBATCH -e native_%j.err

source "${CONDA_BASE:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-atombridge}"
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT"
python scripts/train.py --phase native --epochs 20 --batch-size 2 --accumulate 8 \
  --output weights/native_full.pt --save-every 1
