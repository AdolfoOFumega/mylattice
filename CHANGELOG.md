# Changelog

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
- **Neural-network inference:** `mylattice-ml` command (same as `python -m mylattice.ml`), with the exponential
  coefficient law (beta, gamma).

No change of results or defaults of the existing functions (`Lattice2D`, `MultiLattice`, `get_density`).

## 0.2.0

- Exact sparse harmonic spectrum and Tersoff–Hamann vacuum decay (`mylattice.spectral`; `vacuum_decay=True` by
  default in `get_density`).
- Machine-learning inference of the model parameters (`mylattice.ml`).

## 0.1.0

- Original version used for the first figures of the paper (tag `paper-baseline`).
