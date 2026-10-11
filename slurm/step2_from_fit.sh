#!/bin/bash
# Step 2 of the two-step protocol conditioned on a given step-1 geometry (FIT: fit.json of `infer`, with its
# report.json next to it for the network widths), e.g. when the step-1 networks of two configs found different
# geometric twins and the one with the better reconstruction is kept. Same commands as the second half of
# two_step.sh: condition -> train -> evaluate -> infer.
#   sbatch [--export=ALL,OVERRIDE=...,SUFFIX=...] slurm/step2_from_fit.sh CONFIG IMAGE FIT [STEPS]
# Outputs: configs/<name>_<SUFFIX>.yaml, runs/<name>_<SUFFIX>/, reports/<name>_<SUFFIX>/{metrics_test.json,step2}
#SBATCH --job-name=mlat-step2
#SBATCH --time=03:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --partition=gpu-h100-80g,gpu-a100-80g,gpu-h200-141g-short
#SBATCH --output=/scratch/phys/t30428-staff/adolfo/calculos/high_order_moire_ml/slurm_logs/%x-%j.out
set -eo pipefail
CONFIG=${1:?usage: sbatch step2_from_fit.sh CONFIG IMAGE FIT [STEPS]}
IMAGE=${2:?usage: sbatch step2_from_fit.sh CONFIG IMAGE FIT [STEPS]}
FIT=${3:?usage: sbatch step2_from_fit.sh CONFIG IMAGE FIT [STEPS]}
STEPS=${4:-20000}
source /scratch/phys/t30428-staff/adolfo/codes/mylattice/slurm/env.sh
cd "$MYLATTICE_CODE"
NAME=$(python -c "import yaml; print(yaml.safe_load(open('$CONFIG'))['name'])")
ML="python -m mylattice.ml"
SUFFIX=${SUFFIX:-2step}
REPORT="$MYLATTICE_ML_ROOT/reports/${NAME}_${SUFFIX}"
COND="$MYLATTICE_ML_ROOT/configs/${NAME}_${SUFFIX}.yaml"
mkdir -p "$MYLATTICE_ML_ROOT/configs" "$REPORT"
echo "step-1 geometry from $FIT"
$ML condition "$CONFIG" --fit "$FIT" --widths network --name "${NAME}_${SUFFIX}" --steps "$STEPS" \
    ${STEP2_BASE:+--base "$STEP2_BASE"} ${OVERRIDE:+--override "$OVERRIDE"} --out "$COND"
$ML train "$COND" --time-limit 150
$ML evaluate "$COND" --split test --n 8192 --device cuda --out "$REPORT"
$ML infer "$COND" --image "$IMAGE" --no-refine --out "$REPORT/step2"
[ -f "$REPORT/step2/fit.json" ] || { echo "!!! no step-2 fit"; exit 1; }
echo "project folder: $(du -sh "$MYLATTICE_ML_ROOT" | cut -f1), $(find "$MYLATTICE_ML_ROOT" -type f | wc -l) files"
