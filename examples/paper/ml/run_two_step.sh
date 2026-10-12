#!/bin/bash
# Two-step machine-learning inference of one STM image, on a computer with a GPU (no job scheduler needed).
#
#   bash run_two_step.sh CONFIG IMAGE [OUTPUT_FOLDER]
#
#   CONFIG  configuration of the system (e.g. nibr2_hopg.yaml, or one written with `mylattice-ml init-config`)
#   IMAGE   the measured image (.sxm, .dat, .npy/.npz, text matrix or PNG; set its size in the config:
#           experiment.scan_size or experiment.scale_bar)
#
# Step 1 trains the network of CONFIG over its wide priors (once per system, a few hours on one GPU; skipped if
# runs/<name>/best.pt exists) and estimates the geometry. Step 2 trains a second network for this image with the
# geometry pinned to +-3 sigma of step 1 (about half an hour) and estimates the amplitudes, beta, gamma and z.
# The registry comes from the Fourier phases of the image; no iterative fit. See docs/ml_inference.md.
#
# Results: OUTPUT_FOLDER/step1/ and OUTPUT_FOLDER/step2/ (fit.json, report.json, comparison.png,
# reconstruct_main.py); OUTPUT_FOLDER/step2/fit.json is a system file for `mylattice simulate/compare`.
# On a cluster, run the same commands inside your batch jobs (example Slurm scripts in slurm/).
set -euo pipefail
CONFIG=${1:?usage: bash run_two_step.sh CONFIG IMAGE [OUTPUT_FOLDER]}
IMAGE=${2:?usage: bash run_two_step.sh CONFIG IMAGE [OUTPUT_FOLDER]}
NAME=$(python -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['name'])" "$CONFIG")
OUT=${3:-two_step_${NAME}_$(basename "${IMAGE%.*}")}
RUNS=$(dirname "$CONFIG")/runs
mkdir -p "$OUT"

if [ ! -f "$RUNS/$NAME/best.pt" ]; then
  echo "== step 1: training the network of $NAME (several hours on one GPU; resumes if interrupted)"
  mylattice-ml train "$CONFIG"
fi
echo "== step 1: geometry of $IMAGE"
mylattice-ml infer "$CONFIG" --image "$IMAGE" --no-refine --out "$OUT/step1"

echo "== step 2: network for this image, geometry pinned to +-3 sigma of step 1"
mylattice-ml condition "$CONFIG" --fit "$OUT/step1/fit.json" --widths network --name "${NAME}_step2" \
    --out "$OUT/step2_config.yaml"
mylattice-ml train "$OUT/step2_config.yaml"
mylattice-ml infer "$OUT/step2_config.yaml" --image "$IMAGE" --no-refine --out "$OUT/step2"

echo "== result"
mylattice simulate "$OUT/step2/fit.json" --out "$OUT/step2_simulation" -n 20
echo "two-step result in $OUT/step2 (fit.json, report.json, comparison.png)"
