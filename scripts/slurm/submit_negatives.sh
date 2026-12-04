#!/bin/bash
#SBATCH -J bridge_neg
#SBATCH -p ap005_hl
#SBATCH -N 1
#SBATCH -G 1
#SBATCH -c 24
#SBATCH -o negatives_%j.log
#SBATCH -e negatives_%j.err

source "${CONDA_BASE:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-atombridge}"
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT"
python scripts/make_negatives.py --workers 24 --count 2 --seed 43
