# mylattice

Simulation of STM images of van der Waals heterostructures with high-order moiré
modulations: primary lattices (atomic lattices, CDWs, stripe orders) are combined into a
density with self and cross harmonics up to a given order, and its FFT is analysed.

## Model

For primary lattices ℓ with amplitudes A_ℓ,

    φ_ℓ(r) = (A_ℓ/2) Σ_G Σ_τ exp[iG·(r−τ)]
    ρ(r)   = s₁ Σ_ℓ φ_ℓ + Σ_{n=2..N} [ s_n Σ_ℓ φ_ℓⁿ + c_n Σ_cross Π_ℓ φ_ℓ^{m_ℓ} ]

(`intensity` = A_ℓ, `self_factors` = s_n, `cross_factors` = c_n), normalized to [0, 1].

## Usage

```python
import sys
sys.path.append("/path/to/mylattice/src")
from mylattice import Lattice2D, MultiLattice

HOPG = Lattice2D(lattice_type="honeycomb", a=2.456, alpha=11.5)
NiBr2 = Lattice2D(lattice_type="triangular", a=3.42, alpha=6.5)
stripe = Lattice2D(lattice_type="stripe", a=27.7, alpha=63.5)
ml = MultiLattice([HOPG, NiBr2, stripe], intensity=[0.3, 1.0, 0.2])

ml.get_density(grid_size=200, scan_area=140, order=3,
               self_factors=[1.0, 0.8, 0.4], cross_factors=[0.0, 5.0, 2.0],
               z_tip=2.0,                       # vacuum decay (on by default)
               get_FFT=True, use_window=True, window="circular",
               mark_orders=True)                # mark the g2, g3 harmonics on the FFT
```

`get_density` writes `STM_density.txt` (and `STM_FFT.txt`, `reciprocal_neighbors.txt`,
`harmonic_peaks.txt` with `get_FFT`/`mark_orders`) and plots. Side-effect-free versions:

```python
density, x, y = ml.compute_density(grid_size=200, scan_area=140, order=3, ...)
magnitude, kx, ky = ml.compute_fft(density, x, use_window=True, window="circular")
spectrum = ml.compute_spectrum(order=3, ...)      # exact list of Fourier components
table = spectrum.peak_table()                     # q, amplitude, order, lattices of every peak
```

`get_density(..., return_arrays=True)` returns `(density, X, Y, magnitude, kx, ky)` and
`save_txt=False`, `show=False` switch off the files and `plt.show()`.

## Vacuum decay

The tunnelling current probes the LDOS at the tip, where a Fourier component of wavevector
q of the surface LDOS is attenuated (Tersoff–Hamann) by

    D(q) = exp(−z (√(4κ² + q²) − 2κ)),    κ = 0.5123 √φ[eV] Å⁻¹ (1.087 Å⁻¹ for φ = 4.5 eV)

so the moiré and stripe modulations (small q) survive further from the surface than the
atomic corrugation (large q). mylattice applies D to the **true** wavevector q = ΣG of every
harmonic of the density, using an exact enumeration of its Fourier components
(`mylattice.spectral`); components above the Nyquist frequency of the grid alias exactly as
in the original calculation, but are damped according to their true |q|.

| keyword | default | meaning |
|---|---|---|
| `vacuum_decay` | `True` | apply D(q) |
| `z_tip` | `2.0` | effective tip–sample distance (Å) |
| `kappa` | `None` | decay constant (1/Å), default from `work_function` |
| `work_function` | `4.5` | barrier height (eV) |
| `spectral_sigma` | `None` | exact Gaussian blur exp(−σ²q²/2), σ in Å |

Notes:

* `z_tip` is an effective distance. At small q, D ≈ exp(−z q²/4κ), a Gaussian blur of width
  √(z/2κ): the vacuum decay replaces the Gaussian smearing. Keep `gaussian_smearing=False`
  (the default) when it is on; `z_tip = 2 Å` damps the spectrum about as much as the
  `sigma = 1.2` px smearing used for the paper figures.
* **`vacuum_decay=False` reproduces the original calculation** (and the paper figures)
  exactly; it uses the original real-space products.
* `examples/vacuum_decay_nibr2.py` scans z for NiBr2 on HOPG.

## Output files

`STM_FFT.txt` keeps its original layout: the first two columns hold the real-space x, y
grid (not kx, ky). Pass `fft_txt_kspace=True` to write the true kx, ky in 1/Å.

## Tests

```bash
python3 -m pytest -q tests          # PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 if old plugins interfere
```

`tests/data/baseline_v0.npz` pins the outputs of the version used for the paper
(`paper-baseline` tag); `tests/generate_baseline.py` documents how it was produced.

## ML inference of the parameters (`mylattice.ml`, needs torch, pyyaml, pillow)

Given an STM image of a heterostructure, infer the lattice constants and angles of the
primary lattices, their amplitudes A_ℓ, the self/cross factors s_n, c_n and the vacuum-decay
distance z, such that mylattice reconstructs the image and its FFT.

1. **Config** (`examples/ml/nibr2_hopg/nibr2_hopg_stripe_o3.yaml`): the primary lattices
   (`material` from `mylattice/ml/materials.py` or a `type`), priors of every parameter, image
   geometry targeted to the experiment, artifact model, network and training.
2. **Network**: a two-branch CNN (real space + log|FFT|) trained on synthetic images generated
   on the fly on the GPU (exact batched port of the harmonic spectrum + STM artifacts), with
   uncertainties (β-NLL, von Mises). Fixed sets are stored as recipes (parameters + seed).
3. **Refinement**: a differentiable fit of the model to the experimental image (FFT and real
   space, lattice translations, scan drift) starting from the network or from a manual fit.

```bash
export PYTHONPATH=/path/to/mylattice/src
CFG=examples/ml/nibr2_hopg/nibr2_hopg_stripe_o3.yaml
python -m mylattice.ml init-config --name myfilm --lattice NiBr2 --lattice graphite --stripe 15-45 \
    --image scan.png --scale-bar 50 --pixel-size 0.5 --out myfilm.yaml     # config from the database
python -m mylattice.ml check-config $CFG            # priors, harmonic structure, reference fit
python -m mylattice.ml prior-check $CFG             # synthetic samples next to the experiment
python -m mylattice.ml refine $CFG --init reference --out out_refine     # CPU, ~30 s
python -m mylattice.ml infer $CFG --checkpoint runs/.../best.pt --out out_infer
python -m mylattice.ml bench-refine $CFG --truth out_refine/fit.json    # convergence benchmark
```

Outputs of `refine`/`infer`: `fit.json`, `report.json` (metrics before/after, Laplace
uncertainties and correlations, derived quantities: twists, moiré periods, calibrated lattice
constants), `comparison.png` and `reconstruct_main.py` (a mylattice script of the fit).

**Triton** (`slurm/`, Slurm only): `sync_to_triton.sh` (local), then
`sbatch slurm/run_tests.sh`, `sbatch slurm/train.sh CFG [seed]` (or `--array=1-5` for an
ensemble), `sbatch slurm/benchmark.sh CFG`. Runs and recipe sets go to
`$MYLATTICE_ML_ROOT` (`/scratch/phys/t30428-staff/adolfo/calculos/high_order_moire_ml`);
`storage.max_gb` / `storage.max_files` guard the disk and file budget.

**Identifiability** (what the data can and cannot fix):

* Min-max normalization hides (A, s_n, c_n) → (λA, λ^{1−n} s_n, λ^{1−n} c_n): the reference
  lattice has A = 1 and s₁ = 1.
* Over the observed |q| range the vacuum decay is nearly a Gaussian blur
  (z_eff ≈ z + 2.4 σ²): the blur is fixed to 0 and z is an effective decay.
* Rendered images (PNG/JPG) have an unknown display nonlinearity, which shifts (s₂, c₂) by
  (γ, 2γ): positions and angles are robust, amplitudes are provisional; c₂ − 2s₂ is reported.
* Lattice constants are in image units (scanner calibration); `calibration` rescales them
  with a lattice of known constant (e.g. HOPG).
