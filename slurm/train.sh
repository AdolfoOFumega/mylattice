#!/bin/bash
# Train the network of a config on one GPU, then evaluate it on the test set.
#   sbatch slurm/train.sh CONFIG [seed]
#   sbatch --array=1-5 slurm/train.sh CONFIG          (ensemble: seed = array index)
# Stops cleanly after --time-limit minutes; resubmitting resumes from last.pt.
#SBATCH --job-name=mlat-train
#SBATCH --time=12:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --partition=gpu-h100-80g,gpu-a100-80g,gpu-h200-141g-short
#SBATCH --output=%x-%j.out
set -eo pipefail
CONFIG=${1:?usage: sbatch train.sh CONFIG [seed]}
SEED=${2:-${SLURM_ARRAY_TASK_ID:-}}
source "${MYLATTICE_SITE:-$HOME/.config/mylattice/site.sh}"   # your folders: see slurm/README.md
source "$MYLATTICE_CODE/slurm/env.sh"
cd "$MYLATTICE_CODE"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -m mylattice.ml train "$CONFIG" ${SEED:+--seed $SEED} --time-limit 680
python -m mylattice.ml evaluate "$CONFIG" ${SEED:+--seed $SEED} --split test --n 8192 --device cuda
echo "project folder: $(du -sh "$MYLATTICE_ML_ROOT" | cut -f1), $(find "$MYLATTICE_ML_ROOT" -type f | wc -l) files"
