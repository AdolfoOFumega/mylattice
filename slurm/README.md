# Slurm scripts (Triton, Aalto University)

The batch scripts used for the paper on the Triton cluster. They are examples: adapt them to your cluster
before using them:
- copy `site.example.sh` to `~/.config/mylattice/site.sh` on the cluster and set your folders in it:
  `MYLATTICE_CODE` (this repository) and `MYLATTICE_ML_ROOT` (runs, data and reports);
- the module and conda environment in `env.sh`;
- the partitions in the `#SBATCH` lines.

Submit the jobs from a folder outside the repository, with the full path of the script: the logs
(`<job name>-<job id>.out`) are written to the folder you submit from.

| script | use |
|---|---|
| `site.example.sh` | template of `site.sh`, the folders of your installation |
| `env.sh` | environment of every job (sourced by the others) |
| `train.sh CONFIG [seed]` | train the network of a configuration, then evaluate it on the test set |
| `two_step.sh CONFIG IMAGE` | two-step protocol for one image (step-1 inference, step-2 training and inference) |
| `step2_from_fit.sh CONFIG IMAGE FIT` | step 2 conditioned on a given step-1 geometry |
| `run_tests.sh`, `benchmark.sh`, `postprocess.sh`, `law_pilot.sh` | tests, benchmarks and pilot jobs of the paper campaign |
| `sync_to_triton.sh` | copy the code to the cluster (run locally) |

On a single computer with a GPU, `examples/paper/ml/run_two_step.sh` runs the same protocol without Slurm (see
docs/ml_inference.md).
