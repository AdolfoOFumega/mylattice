# Changelog

## Unreleased

- Links to the Zenodo records of the code and of the measured images and trained networks of the paper.

## 0.4.0 (2026-12) — first public release: interactive platform, tutorial notebook

- **Interactive platform** (`mylattice-gui`, Panel, in the web browser; `mylattice.gui`): definition of the system
  (database materials, custom lattices, stripes, superstructures, examples), manual exploration (static view and
  one angle in real time), loading of raw scans, network registry and compatibility, network estimate and
  refinement with progress and cancel, reconstruction and FFTs with the harmonics circled, parameters with 68 %
  intervals, training of new networks on a computer cluster (SSH + Slurm) or on this computer. Help on every
  control. See docs/gui.md.
  - The region to analyse is drawn on the scan and can be dragged; layers can be rotated together; every group of
    harmonics has its own colour; the results show the residual and its FFT.
- **Start without a network:** `analysis.start_from_peaks` (a button in the Data page) sets the system from the
  peaks detected in the scan, before the refinement. Comparison with the networks on 48 synthetic images in
  `examples/dev/protocol_benchmark/`.
- **Materials:** polytype of every dichalcogenide and dihalide (1H, 1T, 1T′, Td), more 1T compounds.
- **Row spacing and lattice constant** are named separately in the peak tables and the moiré periods.
- **Tutorial notebook** `tutorials/mylattice_tutorial.ipynb` (source: `mylattice_tutorial.py`, jupytext).
- **Library:**
  - harmonic structures cached across systems (fast re-simulation); `simulate(prune_tol=, single_precision=)`;
    `Heterostructure.peaks`, `to_yaml`, `to_python`; components on the same wavevector merged before synthesis;
  - `mylattice.io.open_scan` / `ScanFile` (channels, metadata, bytes input); Createc `[Paramco32]` and
    `[Parameter]` files; scan rotation and setpoint in the metadata; `to_grid(center=)`;
  - `mylattice.ml.api` (in-memory inference), `mylattice.ml.networks` (registry), `mylattice.ml.builder`
    (network configurations), `mylattice.ml.cluster` and `mylattice-ml cluster ...` (training on clusters);
  - `mylattice.examples` (example systems, synthetic measurements); `analysis.find_peaks` about 8 times faster on
    large images.
- **Fixes:** the size stored in a raw file is no longer replaced by `experiment.scan_size` of a network config
  (`--scan-size` overrides it explicitly); library functions no longer switch the matplotlib backend; the grid of
  `mylattice fit` / `refine_from_system` is fine enough for the first-order peaks (256 px, or up to 512 px when
  needed; before, large atomic-resolution scans such as 40 nm of graphene/hBN lost their atomic peaks and the
  Fourier stages of the fit were skipped), and the layers a grid cannot resolve are reported; the fit of a
  first-order model (N = 1) no longer fails when it computes the uncertainties.
- **Packaging:** Python >= 3.10; extras `gui`, `notebook`, `all`; `environment.yml`; CI on Linux, Windows and
  macOS (core, GUI, ML, notebook). Development configurations moved to `examples/dev/`.

## 0.3.0 (2026-10) — release with the paper

User-friendly interface for experimental users:
- **Python interface.** `Layer`, `Heterostructure`, `Simulation`, `HarmonicTable` use the notation of the paper
  (amplitudes A, nonlinearity beta, coupling gamma, order N, vacuum decay z). They support superstructures tied
  to a parent layer, system files (YAML/JSON) and loading the results of the fits (`from_fit`).
- **`mylattice` command line:** `materials`, `init`, `simulate`, `harmonics`, `peaks`, `search`, `compare`, `fit`.
- **`mylattice.analysis`:**
  - loading of measured images;
  - levelling and Fourier power;
  - peak detection;
  - assignment of every measured peak to a harmonic of the model;
  - search of the orientation of a hidden layer;
  - comparison figures.
- **`mylattice.fitting`:** CPU refinement of a system file against a measured image (needs PyTorch).
- **Image formats:** Nanonis `.sxm` reader, Createc `.dat` reader, text matrices (Gwyddion/WSxM export), plus the
  existing `.npy`/`.npz` and screenshots. The image readers (`mylattice.io`) and the materials database
  (`mylattice.materials`) moved to the core package; the old `mylattice.ml.io` and `mylattice.ml.materials`
  imports still work.
- **Plots** in the style of the paper (`mylattice.plotting`).
- **Documentation:** a step-by-step tutorial with a sample image, `examples/paper/` reproducing the calculations of
  the manuscript, documentation pages in `docs/`, license, citation file and a test workflow.
- **Inference protocol of the paper: network + refinement.** `mylattice-ml infer` estimates all parameters with the
  network and refines them against the image on a CPU (minutes, no retraining per image):
  - `benchmark-refine` / `calibrate-refine`: errors of the protocol on synthetic test images and calibration of
    the refinement uncertainties (`refine_calibration.json` next to the network; `infer` then reports calibrated
    68 % intervals);
  - screening of moiré twins by the larger of the real-space and log-spectrum misfits;
  - no network prior on parameters whose network interval reaches beyond the training range;
  - a non-finite step restores the last finite parameters; `infer --init FIT` refines model hypotheses with the
    network prior. The second network trained per image (step 2) remains available as an option.
- **Neural-network inference:** `mylattice-ml` command (same as `python -m mylattice.ml`), with the exponential
  coefficient law (beta, gamma).

- **Synthetic stand-ins of the measured images** of the paper (`examples/paper/data/measurements/`, text
  matrices with STM artifacts, generated by `make_synthetic_measurements.py`); the example scripts analyse them by
  default. `mylattice-ml synth --keep-registry`.
- **Neural networks:**
  - the exponential law (beta, gamma) is the default coefficient model of the configurations (`init-config`, and
    configs without coefficients); configs with per-order `s`/`c` keep the free model;
  - `tools/package_networks.py` packages trained networks for publication.
- Removed the obsolete `lattices_v1_old.py`.

No change of results or defaults of `Lattice2D`, `MultiLattice` and `get_density`.

## 0.2.0

- Exact sparse harmonic spectrum and Tersoff–Hamann vacuum decay (`mylattice.spectral`; `vacuum_decay=True` by
  default in `get_density`).
- Machine-learning inference of the model parameters (`mylattice.ml`).

## 0.1.0

- Original version used for the first figures of the paper (tag `paper-baseline`).
