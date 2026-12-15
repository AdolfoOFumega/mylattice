#!/bin/bash
# Push the mylattice code to Triton (run locally), with your site.sh (folders on the cluster, see README.md).
#   slurm/sync_to_triton.sh [IMAGE FOLDER]     also copy an experimental image to data/experiments/FOLDER
# Never deletes anything on Triton; runs/ and data/ live in the project folder, not in the code.
set -euo pipefail
cd "$(dirname "$0")/.."
SITE=${MYLATTICE_SITE:-$HOME/.config/mylattice/site.sh}
source "$SITE"
CODE=$MYLATTICE_CODE
ROOT=$MYLATTICE_ML_ROOT
HOST=${MYLATTICE_HOST:-triton.aalto.fi}
ssh "$HOST" "mkdir -p '$CODE' '$ROOT/data/experiments/${2:-}' '$ROOT/.cache/matplotlib' ~/.config/mylattice"
rsync -az --exclude '__pycache__' --exclude '*.egg-info' --exclude '.git' --exclude '.pytest_cache' \
  --exclude 'examples/output_*' --exclude 'runs/' --exclude '*.out' ./ "$HOST:$CODE/"
rsync -az "$SITE" "$HOST:.config/mylattice/site.sh"
[ -z "${1:-}" ] || rsync -az "$1" "$HOST:$ROOT/data/experiments/${2:+$2/}"
echo "synced to $CODE"
