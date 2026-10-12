# Slurm scripts (Triton, Aalto University)

The batch scripts used for the paper on the Triton cluster. They are examples: adapt `env.sh` to your cluster
before using them:
- the module and conda environment;
- `MYLATTICE_CODE`, the folder of this repository on the cluster;
- `MYLATTICE_ML_ROOT`, where runs, data and reports are stored;
- the partitions in the `#SBATCH` lines.

| script | use |
|---|---|
| `env.sh` | environment of every job (sourced by the others) |
| `train.sh CONFIG [seed]` | train the network of a configuration, then evaluate it on the test set |
| `two_step.sh CONFIG IMAGE` | two-step protocol for one image (step-1 inference, step-2 training and inference) |
| `step2_from_fit.sh CONFIG IMAGE FIT` | step 2 conditioned on a given step-1 geometry |
| `run_tests.sh`, `benchmark.sh`, `postprocess.sh`, `law_pilot.sh` | tests, benchmarks and pilot jobs of the paper campaign |
| `sync_to_triton.sh` | copy the code to the cluster (run locally) |

On a single computer with a GPU, `examples/paper/ml/run_two_step.sh` runs the same protocol without Slurm (see
docs/ml_inference.md).
