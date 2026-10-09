#!/bin/bash
# Tests + GPU self-test (parity with the CPU engine, timings, 300 training steps).
#   sbatch slurm/run_tests.sh [CONFIG]
#SBATCH --job-name=mlat-tests
#SBATCH --time=00:25:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --partition=gpu-debug
#SBATCH --output=/scratch/phys/t30428-staff/adolfo/calculos/high_order_moire_ml/slurm_logs/%x-%j.out
set -eo pipefail
CONFIG=${1:-examples/ml/nibr2_hopg/nibr2_hopg_stripe_o3.yaml}
source /scratch/phys/t30428-staff/adolfo/codes/mylattice/slurm/env.sh
cd "$MYLATTICE_CODE"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -m pytest -q -p no:cacheprovider tests
python -m mylattice.ml smoke "$CONFIG" --steps 300
