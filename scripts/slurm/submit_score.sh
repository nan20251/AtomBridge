#!/bin/bash
#SBATCH -J bridge_score
#SBATCH -p ap005_hl
#SBATCH -N 1
#SBATCH -G 1
#SBATCH -c 12
#SBATCH -t 12:00:00
#SBATCH -o score_%j.log
#SBATCH -e score_%j.err

source "${CONDA_BASE:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-atombridge}"
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT"
MANIFEST="${MANIFEST:?需要 MANIFEST=...}"
OUT="${OUT:-outputs/scores.csv}"
python scripts/score_poses.py --manifest "$MANIFEST" --weights weights/ranking.pt --output "$OUT"
