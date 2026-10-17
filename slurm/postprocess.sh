#!/bin/bash
# Everything after training, for one config (submit with --dependency=afterok:<training job>):
#   test-set benchmark (20k), recovery of the reference fit, noise sweep, worked examples
#   (synthetic measurements at the reference fit with z = 0 and 2 A), the paper-figure draft
#   for the Fig. 1 config and, with IMAGE, inference on the experimental image.
#   sbatch --dependency=afterok:JOB slurm/postprocess.sh CONFIG [IMAGE [TRUTH]]   (TRUTH: fit.json of the image)
# Outputs: $MYLATTICE_ML_ROOT/reports/<config name>/
#SBATCH --job-name=mlat-post
#SBATCH --time=03:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --partition=gpu-h100-80g,gpu-a100-80g,gpu-h200-141g-short
#SBATCH --output=/scratch/phys/t30428-staff/adolfo/calculos/high_order_moire_ml/slurm_logs/%x-%j.out
set -o pipefail
CONFIG=${1:?usage: sbatch postprocess.sh CONFIG [IMAGE [TRUTH]]}
IMAGE=${2:-}
TRUTH=${3:-}
source /scratch/phys/t30428-staff/adolfo/codes/mylattice/slurm/env.sh
cd "$MYLATTICE_CODE"
NAME=$(python -c "import yaml; print(yaml.safe_load(open('$CONFIG'))['name'])")
REPORT="$MYLATTICE_ML_ROOT/reports/$NAME"
mkdir -p "$REPORT"
ML="python -m mylattice.ml"
step() { echo "=== $*"; "$@" || echo "!!! step failed: $*"; }

step $ML evaluate "$CONFIG" --split test --n 20000 --device cuda --out "$REPORT"
step $ML generate "$CONFIG" --split bench_manual --n 512 --reference
step $ML evaluate "$CONFIG" --split bench_manual --n 512 --device cuda --out "$REPORT"
step $ML noise-sweep "$CONFIG" --device cuda --n 200 --refine-n 10 --iterations 400 --out "$REPORT/noise_sweep"
for Z in 0 2; do
  step $ML synth "$CONFIG" --z $Z --noise 0.2 --seed 7 --out "$REPORT/example_z$Z"
  step $ML infer "$CONFIG" --image "$REPORT/example_z$Z/measurement.npz" --truth "$REPORT/example_z$Z/truth.json" \
       --iterations 800 --out "$REPORT/example_z$Z/infer"
done
if [ -n "$IMAGE" ]; then
  step $ML infer "$CONFIG" --image "$IMAGE" ${TRUTH:+--truth "$TRUTH"} --iterations 800 --out "$REPORT/infer_experiment"
fi
if [[ "$NAME" == fig1_bilayer_paper ]]; then
  for Z in 0 2; do
    step python examples/dev/fig1_bilayer/paper_figure.py --example "$REPORT/example_z$Z/infer" --run "$REPORT" \
         --sweep "$REPORT/noise_sweep/noise_sweep.json" --out "$REPORT/figure_z$Z"
  done
fi
echo "project folder: $(du -sh "$MYLATTICE_ML_ROOT" | cut -f1), $(find "$MYLATTICE_ML_ROOT" -type f | wc -l) files"
