#!/bin/bash
# Benchmarks of a trained config: test set and recovery of the reference (manual) fit.
#   sbatch slurm/benchmark.sh CONFIG [seed]
#SBATCH --job-name=mlat-bench
#SBATCH --time=02:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --partition=gpu-a100-80g,gpu-h100-80g,gpu-h200-141g-short
#SBATCH --output=/scratch/phys/t30428-staff/adolfo/calculos/high_order_moire_ml/slurm_logs/%x-%j.out
set -eo pipefail
CONFIG=${1:?usage: sbatch benchmark.sh CONFIG [seed]}
SEED=${2:-}
source /scratch/phys/t30428-staff/adolfo/codes/mylattice/slurm/env.sh
cd "$MYLATTICE_CODE"
python -m mylattice.ml evaluate "$CONFIG" ${SEED:+--seed $SEED} --split test --n 20000 --device cuda
python -m mylattice.ml generate "$CONFIG" --split bench_manual --n 512 --reference
python -m mylattice.ml evaluate "$CONFIG" ${SEED:+--seed $SEED} --split bench_manual --n 512 --device cuda
echo "project folder: $(du -sh "$MYLATTICE_ML_ROOT" | cut -f1), $(find "$MYLATTICE_ML_ROOT" -type f | wc -l) files"
