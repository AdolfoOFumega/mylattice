# Low-level interface

The original interface of mylattice is still available. It builds the density with independent self and cross
factors s_n, c_n for every order, which generalizes Eq. 5 of the paper, and writes text files for plotting
programs such as Veusz.

```python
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

`get_density` writes `STM_density.txt` (and `STM_FFT.txt`, `reciprocal_neighbors.txt`, `harmonic_peaks.txt` with
`get_FFT`/`mark_orders`) and plots. Side-effect-free versions:

```python
density, x, y = ml.compute_density(grid_size=200, scan_area=140, order=3, ...)
magnitude, kx, ky = ml.compute_fft(density, x, use_window=True, window="circular")
spectrum = ml.compute_spectrum(order=3, ...)      # exact list of Fourier components
table = spectrum.peak_table()                     # q, amplitude, order, lattices of every peak
```

The exponential law of the paper (β, γ) in this interface:

```python
from mylattice import exponential_coefficients
s, c = exponential_coefficients(beta=0.32, gamma=1.0, order=3)
density, x, y = ml.compute_density(order=3, self_factors=s, cross_factors=c, cross_weights="multinomial", ...)
```

`get_density(..., return_arrays=True)` returns `(density, X, Y, magnitude, kx, ky)`. With `save_txt=False` and
`show=False`, no files are written and `plt.show()` is not called.

**Grid.** Here x = linspace(−L/2, L/2, N), so the pixel size is L/(N − 1). `Heterostructure.simulate` uses pixel
centres with a pixel size of L/N, as measured images do.

## Vacuum decay keywords

| keyword | default | meaning |
|---|---|---|
| `vacuum_decay` | `True` | apply D(q) |
| `z_tip` | `2.0` | effective tip–sample distance (Å) |
| `kappa` | `None` | decay constant (1/Å), default from `work_function` |
| `work_function` | `4.5` | barrier height (eV) |
| `spectral_sigma` | `None` | exact Gaussian blur exp(−σ²q²/2), σ in Å |

- **`vacuum_decay=False`** reproduces the original calculation (and the figures of earlier versions)
  exactly, with the original real-space products.
- **`gaussian_smearing`** (a pixel blur) is off by default. Keep it off when the decay is on, which replaces it.

## Output files

`STM_FFT.txt` keeps its original layout: its first two columns hold the real-space x, y grid, not kx, ky.
Pass `fft_txt_kspace=True` to write the true kx, ky in 1/Å.

## Regression tests

`tests/data/baseline_v0.npz` pins the outputs of the version used for the first paper figures (tag
`paper-baseline`). `tests/generate_baseline.py` documents how it was produced.
