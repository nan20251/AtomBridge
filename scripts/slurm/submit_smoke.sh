#!/bin/bash
#SBATCH -J bridge_smoke
#SBATCH -p ap005_hl
#SBATCH -N 1
#SBATCH -G 1
#SBATCH -c 12
#SBATCH -t 24:00:00
#SBATCH -o smoke_%j.log
#SBATCH -e smoke_%j.err

source "${CONDA_BASE:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-atombridge}"
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT"
python scripts/train.py ${ARGS:---phase native --epochs 3 --batch-size 2 --accumulate 8 --sample-limit 64 --output weights/smoke.pt}
