#!/bin/bash
# Push the mylattice code and the experimental images to Triton (run locally).
# Never deletes anything on Triton; runs/ and data/ live in the project folder, not in the code.
set -euo pipefail
cd "$(dirname "$0")/.."
CODE=/scratch/phys/t30428-staff/adolfo/codes/mylattice
ROOT=/scratch/phys/t30428-staff/adolfo/calculos/high_order_moire_ml
ssh triton.aalto.fi "mkdir -p $CODE $ROOT/slurm_logs $ROOT/data/experiments/nibr2 $ROOT/.cache/matplotlib"
rsync -az --exclude '__pycache__' --exclude '*.egg-info' --exclude '.git' --exclude '.pytest_cache' \
  --exclude 'examples/output_*' --exclude 'runs/' --exclude '*.out' ./ "triton.aalto.fi:$CODE/"
EXP="/home/adolfo/calculos/High-order moire modulations/Figures_paper/Figure_NiBr2_HOPG/results_Ales"
rsync -az "$EXP/A241207.231314.png" "triton.aalto.fi:$ROOT/data/experiments/nibr2/"
echo "synced to $CODE"
