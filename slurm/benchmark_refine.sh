#!/bin/bash
# Benchmark of network + refinement on synthetic test images, one bundle of images per array task.
#   sbatch --array=0-<N-1> slurm/benchmark_refine.sh TASKS
# TASKS: one line per bundle, "CONFIG CHECKPOINT IMAGES_CONFIG START COUNT OUT" (IMAGES_CONFIG "-" = the test
# images of CONFIG itself). Combine the bundles afterwards with
#   mylattice-ml calibrate-refine OUT... --out <run>/refine_calibration.json
#SBATCH --job-name=mlat-benchref
#SBATCH --time=06:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4
#SBATCH --partition=batch-milan,batch-csl,batch-skl,batch-hsw
#SBATCH --output=/scratch/phys/t30428-staff/adolfo/calculos/high_order_moire_ml/slurm_logs/%x-%A_%a.out
TASKS=${1:?usage: sbatch --array=0-N benchmark_refine.sh TASKS}
source /scratch/phys/t30428-staff/adolfo/codes/mylattice/slurm/env.sh
read -r CONFIG CHECKPOINT IMAGES START COUNT OUT < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASKS")
[ -n "$OUT" ] || { echo "no task $SLURM_ARRAY_TASK_ID in $TASKS"; exit 1; }
mkdir -p "$(dirname "$OUT")"
python -m mylattice.ml benchmark-refine "$CONFIG" --checkpoint "$CHECKPOINT" \
    $([ "$IMAGES" != "-" ] && echo --images-from "$IMAGES") --start "$START" --count "$COUNT" --out "$OUT"
status=$?
[ $status -eq 0 ] && [ -s "$OUT" ] && echo "bundle done: $OUT" || { echo "bundle FAILED (exit $status)"; exit 1; }
