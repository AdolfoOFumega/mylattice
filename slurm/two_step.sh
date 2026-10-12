#!/bin/bash
# Two-step protocol for one image, in one job (no gradient refinement):
#   step 1  network of CONFIG (geometry): estimate + registry from the Fourier phases of the image
#   step 2  config with the geometry pinned to 3 sigma of the step-1 posterior, network trained on the fly,
#           test-set evaluation, estimate + registry (final result, with reconstruction)
#   sbatch [--dependency=afterok:<job>] slurm/two_step.sh CONFIG IMAGE [TRUTH] [STEPS]
# TRUTH (fit.json of a synthetic image): errors of both steps and the noise sweep at the true parameters.
# Optional environment: STEP2_BASE (config the step-2 config derives from, e.g. a higher order) and OVERRIDE
# (JSON of lattices known from other measurements, see `condition --override`) and SUFFIX (name of the step-2
# run, default 2step: several hypotheses for the same image); pass with sbatch --export=ALL,...
# Outputs: reports/<name>/step1/ (step1_<SUFFIX>/ for a non-default SUFFIX), configs/<name>_2step.yaml, runs/<name>_2step/, reports/<name>_2step/{step2,...}
#SBATCH --job-name=mlat-2step
#SBATCH --time=06:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --partition=gpu-h100-80g,gpu-a100-80g,gpu-h200-141g-short
#SBATCH --output=/scratch/phys/t30428-staff/adolfo/calculos/high_order_moire_ml/slurm_logs/%x-%j.out
set -eo pipefail
CONFIG=${1:?usage: sbatch two_step.sh CONFIG IMAGE [TRUTH] [STEPS]}
IMAGE=${2:?usage: sbatch two_step.sh CONFIG IMAGE [TRUTH] [STEPS]}
TRUTH=${3:-}
STEPS=${4:-20000}
source /scratch/phys/t30428-staff/adolfo/codes/mylattice/slurm/env.sh
cd "$MYLATTICE_CODE"
NAME=$(python -c "import yaml; print(yaml.safe_load(open('$CONFIG'))['name'])")
ML="python -m mylattice.ml"
SUFFIX=${SUFFIX:-2step}
# several images with the same step-1 network: one step-1 folder per SUFFIX
if [ "$SUFFIX" = 2step ]; then STEP1="$MYLATTICE_ML_ROOT/reports/$NAME/step1"; else STEP1="$MYLATTICE_ML_ROOT/reports/$NAME/step1_$SUFFIX"; fi
REPORT="$MYLATTICE_ML_ROOT/reports/${NAME}_${SUFFIX}"
mkdir -p "$MYLATTICE_ML_ROOT/configs" "$REPORT"
COND="$MYLATTICE_ML_ROOT/configs/${NAME}_${SUFFIX}.yaml"

$ML infer "$CONFIG" --image "$IMAGE" ${TRUTH:+--truth "$TRUTH"} --no-refine --out "$STEP1"
$ML condition "$CONFIG" --fit "$STEP1/fit.json" --widths network --name "${NAME}_${SUFFIX}" ${TRUTH:+--reference "$TRUTH"} --steps "$STEPS" \
    ${STEP2_BASE:+--base "$STEP2_BASE"} ${OVERRIDE:+--override "$OVERRIDE"} --out "$COND"
$ML train "$COND" --time-limit 300
$ML evaluate "$COND" --split test --n 8192 --device cuda --out "$REPORT"
$ML infer "$COND" --image "$IMAGE" ${TRUTH:+--truth "$TRUTH"} --no-refine --out "$REPORT/step2"
if [ -n "$TRUTH" ]; then
  $ML noise-sweep "$COND" --device cuda --n 200 --refine-n 10 --iterations 400 --out "$REPORT/noise_sweep"
fi
echo "project folder: $(du -sh "$MYLATTICE_ML_ROOT" | cut -f1), $(find "$MYLATTICE_ML_ROOT" -type f | wc -l) files"
