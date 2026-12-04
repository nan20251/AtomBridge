#!/bin/bash
#SBATCH -J bridge_native_res
#SBATCH -p ap005_hl
#SBATCH -N 1
#SBATCH -G 1
#SBATCH -c 12
#SBATCH -t 96:00:00
#SBATCH -o native_res_%j.log
#SBATCH -e native_res_%j.err

source "${CONDA_BASE:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-atombridge}"
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT"
python scripts/train.py --phase native --epochs 40 --batch-size 4 --accumulate 4 \
  --resume weights/native_full.pt.ep8 --output weights/native_res.pt
