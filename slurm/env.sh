# Sourced by the Slurm scripts: environment of mylattice.ml on Triton.
# Reuses the existing MLTB conda env (torch + CUDA) without modifying it.
module purge
module load mamba/2025.1 triton/2025.1-gcc
module load gcc/13.3.0   # torch JIT-compiles some GPU kernels (needs a C compiler)
export CC=gcc
source activate "$WRKDIR/conda_envs/mltb"
export MYLATTICE_CODE=/scratch/phys/t30428-staff/adolfo/codes/mylattice
export MYLATTICE_ML_ROOT=/scratch/phys/t30428-staff/adolfo/calculos/high_order_moire_ml
export PYTHONPATH="$MYLATTICE_CODE/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
export MPLCONFIGDIR="$MYLATTICE_ML_ROOT/.cache/matplotlib"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
