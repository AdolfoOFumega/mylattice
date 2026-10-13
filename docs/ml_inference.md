# Neural-network inference (two-step protocol)

`mylattice fit` refines a model that you start close to the answer. The neural networks of the paper need no
starting point. They are trained once per system, on synthetic STM images generated on the fly, and then
estimate all parameters of a new image with calibrated uncertainties. This is the method of the paper
(Section "Machine-learning inference of the model parameters", Fig. 2).

Requirements:
- **PyTorch:** `pip install ".[ml]"`.
- **For training,** a GPU with at least 16 GB: a few hours per system, about half an hour per image for
  step 2.
- **For inference** with trained networks, a CPU is enough: about 20 s per image on a laptop, including the
  reconstruction and the figures.

## Computational cost

| task | hardware | time |
|---|---|---|
| train the step-1 network of a system (once) | GPU | 2–5 h (10⁵ steps) |
| step 1 on an image: estimate, registry, reconstruction | CPU | ~20 s |
| train the step-2 network of an image | GPU | ~30 min |
| step 2 on that image | CPU | ~20 s |
| CPU alternative to step 2: `mylattice fit` from the step-1 estimate | CPU | ~1 min |

With the trained networks of the paper (below), **no GPU is needed** for:
- step 1 on new images of the same systems;
- reproducing the step-2 results of the paper images.

## Trained networks of the paper

The networks used in the paper will be published with it (Zenodo; the DOI will be added here). They are packaged
by `tools/package_networks.py` as a folder that unpacks into `examples/paper/ml/`:

```
examples/paper/ml/
    nibr2_hopg.yaml   runs/nibr2_hopg/best.pt                 step 1, NiBr2 on HOPG
    snte_nbse2.yaml   runs/snte_nbse2/best.pt                 step 1, SnTe on NbSe2
    tase2_hopg.yaml   runs/tase2_hopg/best.pt                 step 1, TaSe2 on HOPG
    fig1_bilayer.yaml runs/fig1_bilayer/best.pt               step 1, the system of Fig. 1 (tests of the ML section)
    <system>_step2.yaml  runs/<system>_step2/best.pt          step 2 of the image of the paper
    manifest.json                                             SHA-256 checksums, training steps, validation metrics
```

Each `best.pt` (about 70 MB) contains the weights and the configuration it was trained with. On a CPU:

```bash
cd examples/paper
mylattice-ml infer ml/nibr2_hopg.yaml --image data/measurements/nibr2_hopg_synthetic.txt --no-refine --out step1
mylattice-ml infer ml/nibr2_hopg_step2.yaml --image data/measurements/nibr2_hopg_synthetic.txt --no-refine --out step2
mylattice fit step1/fit.json data/measurements/nibr2_hopg_synthetic.txt --out refined     # CPU alternative to step 2
```

What each network can be used for:
- **A step-1 network** works for any image of its system with the same pixel size and field of view (256 px,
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

2. **Step 1: geometry.** Train the network over the wide priors, then apply it to the image:

   ```bash
   mylattice-ml train my_system_ml.yaml                                   # GPU; checkpoints in runs/<name>/
   mylattice-ml infer my_system_ml.yaml --image scan.sxm --no-refine --out step1
   ```

3. **Step 2: amplitudes.** Train a second network for this image, with the geometry pinned to ±3σ of the
   step-1 estimate. It refines the geometry by an order of magnitude and determines the amplitudes, β, γ and
   z:

   ```bash
   mylattice-ml condition my_system_ml.yaml --fit step1/fit.json --widths network --name my_system_step2 \
       --out step2_config.yaml
   mylattice-ml train step2_config.yaml                                   # GPU, ~30 min
   mylattice-ml infer step2_config.yaml --image scan.sxm --no-refine --out step2
   ```

   `examples/paper/ml/run_two_step.sh CONFIG IMAGE` runs items 2 and 3 (steps 1 and 2 of the protocol) in one
   go.

4. **Result.** `step2/` contains the following files:

   | file | content |
   |---|---|
   | `fit.json` | the parameters; a system file for `mylattice simulate/compare` |
   | `report.json` | network estimates with 68 % intervals, metrics, derived twist angles and moiré periods |
   | `comparison.png` | measurement, reconstruction and residual, in real space and FFT |
   | `reconstruct_main.py` | a script that rebuilds the reconstruction with the low-level interface |

   Lattices known from other measurements (for example the substrate) can be pinned in step 2 with
   `condition --override known.json`.

   **Where things go.**
   - The trained networks are written to `<output>` (default `runs/<name>/`). This path is relative to the folder
     of the configuration file, or to `storage.root` if the config sets it (`${MYLATTICE_ML_ROOT}` in configs
     from `init-config`, if that variable is set).
   - `infer` reads the image size, channel and colour map from the `experiment` section of the config:
     `scan_size`, `scale_bar`, `channel`, `colormap`, `origin`. Adapt it to your image. A `scan_size` there
     overrides the size stored in raw files.
   - **Superstructures** in these configs are written `tie: {to: NbSe2, superstructure: 3x3}` (or `scale`,
     `angle`). In system files they are written `superstructure_of` + `kind`.
   - **Uncertainties.** Only the networks give calibrated ones: their 68 % intervals, in `report.json` under
     `network`. The Laplace uncertainties of a refinement (`mylattice fit`, `mylattice-ml refine`) are lower
     bounds, because they ignore model errors and correlated noise.

## Testing a network on synthetic data

```bash
mylattice-ml evaluate my_system_ml.yaml --split test --n 4096        # errors, coverage, calibration on test images
mylattice-ml synth my_system_ml.yaml --truth truth.json --noise 0.2 --out synthetic   # a measurement of known parameters
mylattice-ml infer my_system_ml.yaml --image synthetic/measurement.npz --truth synthetic/truth.json --out test
```

[examples/paper/ml/fig1_worked_example.py](../examples/paper/ml/fig1_worked_example.py) shows the synthetic
test of the paper on a CPU, using `mylattice fit` instead of the trained networks.

## On a computing cluster

The commands are the same inside batch jobs. `slurm/` contains the Slurm scripts used for the paper on the
Triton cluster of Aalto University (`train.sh`, `two_step.sh`, `env.sh`). Adapt the paths in `env.sh` (code
folder, conda environment, `MYLATTICE_ML_ROOT` for runs and data) and the partitions to your cluster.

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
