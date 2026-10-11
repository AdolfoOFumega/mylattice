#!/bin/bash
# Pilot of a campaign: pytest, then a short version of the whole chain (step-1 training, test evaluation, step-1
# inference, step-2 conditioning + training + evaluation + inference) on CONFIG with IMAGE [TRUTH], under a
# separate name (<name>_pilot). On success (the expected outputs exist) the jobs in HELD (ids separated by ':',
# submitted with --hold) are released; otherwise the jobs in HELD and CANCEL are cancelled. (':' because
# sbatch --export splits its argument at commas.)
#   sbatch --export=ALL,HELD=1:2,CANCEL=3:4 slurm/law_pilot.sh CONFIG IMAGE [TRUTH]
#SBATCH --job-name=mlat-pilot
#SBATCH --time=00:40:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --partition=gpu-h100-80g,gpu-a100-80g,gpu-h200-141g-short
#SBATCH --output=/scratch/phys/t30428-staff/adolfo/calculos/high_order_moire_ml/slurm_logs/%x-%j.out
set -o pipefail
CONFIG=${1:?usage: sbatch law_pilot.sh CONFIG IMAGE [TRUTH]}
IMAGE=${2:?usage: sbatch law_pilot.sh CONFIG IMAGE [TRUTH]}
TRUTH=${3:-}
source /scratch/phys/t30428-staff/adolfo/codes/mylattice/slurm/env.sh
cd "$MYLATTICE_CODE"
ML="python -m mylattice.ml"
PILOT="$MYLATTICE_ML_ROOT/configs/pilot_$(basename "$CONFIG")"
mkdir -p "$MYLATTICE_ML_ROOT/configs"
python - "$CONFIG" "$PILOT" <<'EOF'
import sys, yaml
raw = yaml.safe_load(open(sys.argv[1]))
raw["name"] = raw["name"] + "_pilot"
raw["output"] = f"runs/{raw['name']}"
raw["train"].update(steps=600, warmup_steps=50, log_every=100, checkpoint_every=300)
raw["train"]["val"] = dict(raw["train"].get("val", {}), n=256, every=300)
yaml.safe_dump(raw, open(sys.argv[2], "w"), sort_keys=False)
EOF
NAME=$(python -c "import yaml; print(yaml.safe_load(open('$PILOT'))['name'])")
REPORT="$MYLATTICE_ML_ROOT/reports/$NAME"
fail() { echo "!!! pilot failed: $*"; [ -n "${HELD:-}${CANCEL:-}" ] && scancel ${HELD//[:,]/ } ${CANCEL//[:,]/ }; exit 1; }

python -m pytest -q -p no:cacheprovider tests || fail "pytest"
$ML train "$PILOT" --no-resume --time-limit 15
[ -f "$MYLATTICE_ML_ROOT/runs/$NAME/best.pt" ] || fail "no best.pt"
$ML evaluate "$PILOT" --split test --n 512 --device cuda --out "$REPORT"
[ -f "$REPORT/metrics_test.json" ] || fail "no step-1 test metrics"
$ML infer "$PILOT" --image "$IMAGE" ${TRUTH:+--truth "$TRUTH"} --no-refine --out "$REPORT/step1"
[ -f "$REPORT/step1/fit.json" ] || fail "no step-1 inference"
COND="$MYLATTICE_ML_ROOT/configs/${NAME}_2step.yaml"
$ML condition "$PILOT" --fit "$REPORT/step1/fit.json" --widths network --name "${NAME}_2step" --steps 300 \
    ${TRUTH:+--reference "$TRUTH"} --out "$COND"
[ -f "$COND" ] || fail "no step-2 config"
$ML train "$COND" --no-resume --time-limit 10
$ML evaluate "$COND" --split test --n 512 --device cuda --out "$REPORT/2step"
$ML infer "$COND" --image "$IMAGE" ${TRUTH:+--truth "$TRUTH"} --no-refine --out "$REPORT/2step/step2"
[ -f "$REPORT/2step/step2/fit.json" ] && [ -f "$REPORT/2step/metrics_test.json" ] || fail "no step-2 results"
grep -q '"beta"' "$REPORT/2step/step2/fit.json" || fail "beta missing from the step-2 fit"
echo "pilot OK"
[ -n "${HELD:-}" ] && scontrol release ${HELD//[:,]/ } && echo "released ${HELD}"
# the pilot outputs are not needed further
rm -rf "$MYLATTICE_ML_ROOT/runs/$NAME" "$MYLATTICE_ML_ROOT/runs/${NAME}_2step"
echo "project folder: $(du -sh "$MYLATTICE_ML_ROOT" | cut -f1), $(find "$MYLATTICE_ML_ROOT" -type f | wc -l) files"
