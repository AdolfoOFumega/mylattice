#!/bin/bash
# Two-step protocol for an experimental image, in one job: step-2 config from the step-1 fit of the image
# (geometry pinned, amplitudes free), training of the step-2 network, test-set evaluation and inference.
#   sbatch [--dependency=afterok:<post job>] slurm/two_step.sh CONFIG IMAGE [STEP1_FIT] [STEPS]
# STEP1_FIT defaults to reports/<config name>/infer_experiment/fit.json (written by postprocess.sh with IMAGE).
# Outputs: $MYLATTICE_ML_ROOT/configs/<name>_cond.yaml, runs/<name>_cond/, reports/<name>_cond/
#SBATCH --job-name=mlat-2step
#SBATCH --time=06:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --partition=gpu-h100-80g,gpu-a100-80g,gpu-h200-141g-short
#SBATCH --output=/scratch/phys/t30428-staff/adolfo/calculos/high_order_moire_ml/slurm_logs/%x-%j.out
set -eo pipefail
CONFIG=${1:?usage: sbatch two_step.sh CONFIG IMAGE [STEP1_FIT] [STEPS]}
IMAGE=${2:?usage: sbatch two_step.sh CONFIG IMAGE [STEP1_FIT] [STEPS]}
source /scratch/phys/t30428-staff/adolfo/codes/mylattice/slurm/env.sh
cd "$MYLATTICE_CODE"
NAME=$(python -c "import yaml; print(yaml.safe_load(open('$CONFIG'))['name'])")
FIT=${3:-$MYLATTICE_ML_ROOT/reports/$NAME/infer_experiment/fit.json}
STEPS=${4:-20000}
mkdir -p "$MYLATTICE_ML_ROOT/configs"
COND="$MYLATTICE_ML_ROOT/configs/${NAME}_cond.yaml"
ML="python -m mylattice.ml"
$ML condition "$CONFIG" --fit "$FIT" --steps "$STEPS" --out "$COND"
$ML train "$COND" --time-limit 330
$ML evaluate "$COND" --split test --n 8192 --device cuda --out "$MYLATTICE_ML_ROOT/reports/${NAME}_cond"
$ML infer "$COND" --image "$IMAGE" --iterations 800 --out "$MYLATTICE_ML_ROOT/reports/${NAME}_cond/infer_experiment"
echo "project folder: $(du -sh "$MYLATTICE_ML_ROOT" | cut -f1), $(find "$MYLATTICE_ML_ROOT" -type f | wc -l) files"
