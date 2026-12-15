# Neural-network inference (network + refinement)

`mylattice fit` refines a model that you start close to the answer. The neural networks of the paper need no
starting point. They are trained once per system, on synthetic STM images generated on the fly, and then
estimate all parameters of a new image within seconds. The estimate is then refined against the image (gradient
fit with the same forward model, the network posterior as a prior). This is the method of the paper (Section
"Machine-learning inference of the model parameters", Fig. 2).

Requirements:
- **PyTorch:** `pip install ".[ml]"`.
- **For training,** a GPU with at least 16 GB: a few hours per system.
- **For inference** with a trained network, a CPU is enough: 1–5 min per image on a laptop (network estimate,
  registry, refinement, reconstruction and figures).

## Computational cost

| task | hardware | time |
|---|---|---|
| train the network of a system (once) | GPU | 2–5 h (10⁵ steps) |
| calibrate the uncertainties of the refinement (once per network, optional) | CPU cluster | ~250 images × 1–3 min |
| an image: network estimate + refinement (`mylattice-ml infer`) | CPU | 1–5 min |
| optional, an image: a second network trained for it (step 2) | GPU | ~30 min |

With the trained networks of the paper (below), **no GPU is needed** to analyse new images of the same systems.

## Trained networks of the paper

The networks used in the paper will be published with it (Zenodo; the DOI will be added here). They are packaged
by `tools/package_networks.py` as a folder to unpack into `Documents/mylattice/networks` (found automatically by the
GUI and `mylattice.ml.networks.scan`) or into `examples/paper/ml/` of the repository:

```
examples/paper/ml/
    nibr2_hopg.yaml   runs/nibr2_hopg/best.pt                 NiBr2 on HOPG
    snte_nbse2.yaml   runs/snte_nbse2/best.pt                 SnTe on NbSe2
    tase2_hopg.yaml   runs/tase2_hopg/best.pt                 TaSe2 on HOPG
    fig1_bilayer.yaml runs/fig1_bilayer/best.pt               the system of Fig. 1 (tests of the ML section)
                      runs/<system>/refine_calibration.json   calibration of the refinement uncertainties
    <system>_step2.yaml  runs/<system>_step2/best.pt          optional step-2 networks of the paper images
    manifest.json                                             SHA-256 checksums, training steps, validation metrics
```

Each `best.pt` (about 70 MB) contains the weights and the configuration it was trained with. On a CPU:

```bash
cd examples/paper
mylattice-ml infer ml/nibr2_hopg.yaml --image data/measurements/nibr2_hopg_synthetic.txt --out result
```

What each network can be used for:
- **A network of a system** works for any image of that system with the same pixel size and field of view (256 px,
  see `image` in its configuration), over the prior ranges of the configuration. For other fields of view,
  resample your image (`mylattice-ml infer` does it when the image is larger), or train a new network.
- **A step-2 network** belongs to one image: the image of the paper, or its synthetic stand-in in
  `data/measurements/`, which shares its geometry.

## The protocol

1. **Configuration** (YAML): the lattices with the prior ranges of their parameters, the image geometry (pixels,
   pixel size), the STM artifacts and the training settings. Start from the configurations of the paper in
   [examples/paper/ml/](../examples/paper/ml/), or write one from the materials database. For example, for the
   127.5 Å sample image of the tutorial:

   ```bash
   mylattice-ml init-config --name my_system --lattice NiBr2 --lattice graphite --stripe 15-45 \
       --coefficients exponential --pixels 256 --pixel-size 0.498 \
       --image scan.txt --scan-size 127.5 --out my_system_ml.yaml
   mylattice-ml check-config my_system_ml.yaml        # priors and harmonic structure
   mylattice-ml prior-check my_system_ml.yaml --image scan.txt --out prior_check.png   # do synthetic images look like yours?
   ```

   - **Coefficients.** `--coefficients exponential` gives the model of the paper (β, γ). Without it,
     `init-config` writes independent weights for every order, as in earlier versions.
   - **Pixel size.** `pixels × pixel_size` must not exceed the width of your images (here 256 × 0.498 Å =
     127.5 Å). The networks work on this grid, and larger images are resampled onto its central part.
   - **Image size.** For PNG/JPG images give `--scan-size` (Å) or `--scale-bar` (Å). Raw files carry their
     size.
   - **Lattice-constant priors.** Make them wide enough for the scanner calibration (±5–15 %).
   - **Artifacts.** If your images have large defects, widen the adsorbate and vacancy ranges in `artifacts`.

2. **Network (once per system).** Train it over the wide priors:

   ```bash
   mylattice-ml train my_system_ml.yaml                                   # GPU; checkpoints in runs/<name>/
   ```

3. **Inference of an image: network estimate + refinement.**

   ```bash
   mylattice-ml infer my_system_ml.yaml --image scan.sxm --out result
   ```

   The network estimates all parameters with their uncertainties (seconds). Its geometry (about 0.1 % in the
   lattice constants, a few tenths of a degree in measured images) is not precise enough to place a moiré
   pattern across the image, so the estimate is refined against the image: registry from the Fourier phases,
   then a gradient fit of all parameters to the logarithmic power spectrum and the real-space image, with the
   network posterior as a Gaussian prior on the amplitudes, β, γ and z. Alternative geometries that give the same
   moiré harmonics (moiré twins of a lattice seen through its cross terms) are refined briefly and the one that
   explains the image best is kept (`--no-twins` to skip). `--no-refine` stops after the network estimate.

4. **Uncertainties (once per network).** The refinement gives Laplace standard deviations, which are lower bounds
   (they treat the residual as white noise and the model as exact). Calibrate them on synthetic test images of the
   system, with the same steps as `infer`, in bundles (each bundle is one job on a cluster):

   ```bash
   mylattice-ml benchmark-refine my_system_ml.yaml --start 0 --count 32 --out bench/bench_000.npz
   mylattice-ml benchmark-refine my_system_ml.yaml --start 32 --count 32 --out bench/bench_032.npz   # ... up to ~256
   mylattice-ml calibrate-refine bench/bench_*.npz --out runs/my_system/refine_calibration.json
   ```

   `calibrate-refine` prints the median errors of the network and of the refinement and the scale factor of every
   standard deviation (68 % of the errors within the scaled interval, checked on the other half of the images).
   With `refine_calibration.json` next to `best.pt`, `infer` reports calibrated 68 % intervals (`refined` in
   `report.json`). `slurm/benchmark_refine.sh` runs the bundles as a Slurm array.

5. **Model hypotheses.** To compare alternative models of the same image (e.g. a CDW along each of three
   directions), write each starting point as a fit file and refine it with the prior of the network:

   ```bash
   mylattice-ml infer my_system_ml.yaml --image scan.sxm --init hypothesis_1.json --no-twins --out hyp1
   ```

6. **Optional: a second network for the image (step 2).** A network trained for the image at hand, with the
   geometry pinned to ±3σ of the network estimate, gives network posteriors (calibrated on its own test set) for
   the amplitudes, β, γ and z, at the cost of ~30 min of GPU training per image. On the images of the paper it
   gave the same results as the refinement within the uncertainties.

   ```bash
   mylattice-ml infer my_system_ml.yaml --image scan.sxm --no-refine --out step1
   mylattice-ml condition my_system_ml.yaml --fit step1/fit.json --widths network --name my_system_step2 \
       --out step2_config.yaml
   mylattice-ml train step2_config.yaml                                   # GPU, ~30 min
   mylattice-ml infer step2_config.yaml --image scan.sxm --no-refine --out step2
   ```

   `examples/paper/ml/run_two_step.sh CONFIG IMAGE` runs these steps in one go. Lattices known from other
   measurements (for example the substrate) can be pinned with `condition --override known.json`.

7. **Result.** The output folder contains the following files:

   | file | content |
   |---|---|
   | `fit.json` | the parameters; a system file for `mylattice simulate/compare` |
   | `report.json` | network estimates with 68 % intervals, refined parameters (with calibrated 68 % intervals if available), Laplace standard deviations, candidates (moiré twins), metrics, derived twist angles and moiré periods |
   | `comparison.png` | measurement, reconstruction and residual, in real space and FFT |
   | `reconstruct_main.py` | a script that rebuilds the reconstruction with the low-level interface |

   **Where things go.**
   - The trained networks are written to `<output>` (default `runs/<name>/`). This path is relative to the folder
     of the configuration file, or to `storage.root` if the config sets it (`${MYLATTICE_ML_ROOT}` in configs
     from `init-config`, if that variable is set).
   - `infer` reads the image size, channel and colour map from the `experiment` section of the config:
     `scan_size`, `scale_bar`, `channel`, `colormap`, `origin`. Adapt it to your image. A `scan_size` there
     overrides the size stored in raw files.
   - **Superstructures** in these configs are written `tie: {to: NbSe2, superstructure: 3x3}` (or `scale`,
     `angle`). In system files they are written `superstructure_of` + `kind`.

## Testing a network on synthetic data

```bash
mylattice-ml evaluate my_system_ml.yaml --split test --n 4096        # network: errors, coverage, calibration
mylattice-ml benchmark-refine my_system_ml.yaml --count 32 --out bench.npz   # network + refinement on test images
mylattice-ml synth my_system_ml.yaml --truth truth.json --noise 0.2 --out synthetic   # a measurement of known parameters
mylattice-ml infer my_system_ml.yaml --image synthetic/measurement.npz --truth synthetic/truth.json --out test
```

[examples/paper/ml/fig1_worked_example.py](../examples/paper/ml/fig1_worked_example.py) shows the synthetic
test of the paper on a CPU, using `mylattice fit` instead of the trained networks.

## On a computing cluster

The commands are the same inside batch jobs. `slurm/` contains the Slurm scripts used for the paper on the
Triton cluster of Aalto University (`train.sh`, `benchmark_refine.sh`, `two_step.sh`,
`env.sh`). Set your folders in `site.sh`, and adapt the conda environment in `env.sh` and the partitions to your
cluster ([slurm/README.md](../slurm/README.md)).

## Configuration reference (main keys)

```yaml
name: my_system
system:
  order: 3
  reference: NiBr2                    # amplitude reference (A = 1) and angle reference
  calibration: {lattice: HOPG, a: 2.461}   # optional: report calibrated lattice constants
  lattices:
    - {name: NiBr2, material: NiBr2, a: {log_uniform: [3.0, 4.2]}, angle: {uniform: [0, 60]}, amplitude: {fixed: 1.0}}
    - {name: HOPG, material: graphite, a: {rel: 0.15}, angle: {relative_to: NiBr2, uniform: [-30, 30]},
       amplitude: {log_uniform: [0.02, 3.0]}}
    - {name: CDW, tie: {to: NiBr2, superstructure: 3x3}, amplitude: {log_uniform: [0.01, 1.0]}}   # tied superstructure
  coefficients: {model: exponential, beta: {log_uniform: [0.05, 8]}, gamma: {log_uniform: [0.05, 20]}}
  transfer: {kappa: 1.087, z: {uniform: [0, 5]}, blur_sigma: {fixed: 0.0}}
image: {pixels: 256, pixel_size: 0.5, fast_axis: x, bandlimit: true, fft: {kmin: 0.1, kmax: 4.5}}
artifacts: {...}                      # noise, scan-line artifacts, adsorbates, drift (see the paper configs)
train: {steps: 100000, batch_size: 256, lr: 1.0e-3}
experiment: {path: scan.png, colormap: luminance, scan_size: 127.5, origin: upper}   # or scale_bar: {length_A: 50}
```

Priors can be `fixed`, `uniform`, `log_uniform` or `rel` (relative width around the database value). The
default artifact ranges are listed in Table S1 of the Supplementary Information.
