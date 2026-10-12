# Python interface

```python
from mylattice import Layer, Heterostructure, analysis
```

## Building a model

```python
hopg = Layer.from_material("graphite", name="HOPG", angle=11.2, amplitude=0.43)   # database values
nibr2 = Layer("NiBr2", "triangular", a=3.36, angle=6.6, amplitude=1.0)           # explicit
stripe = Layer.stripe(26.6, angle=64.5, amplitude=0.06)                           # 1D modulation
system = Heterostructure([hopg, nibr2, stripe], order=3, beta=5.5, gamma=1.0, z=4.2, name="NiBr2/HOPG")

# commensurate superstructure (CDW) whose geometry follows its parent layer
tase2 = Layer.from_material("TaSe2-1T", name="TaSe2", angle=28.9, amplitude=0.2)
cdw = Layer.superstructure(tase2, kind="sqrt13", amplitude=1.0, name="CDW")

print(system.summary())                 # layers, twist angles, moire periods
system.save("my_system.yaml")           # system file; Heterostructure.from_file("my_system.yaml") reads it back
other = system.copy(z=2.0, order=4)     # variations
fitted = Heterostructure.from_fit("fit.json")   # result of `mylattice fit` or of the neural networks
```

| class | main attributes and methods |
|---|---|
| `Layer` | `name`, `lattice_type`, `a`, `b`, `angle`, `amplitude`; `Layer.from_material`, `Layer.stripe`, `Layer.superstructure` |
| `Heterostructure` | `layers`, `order`, `beta`, `gamma`, `z`, `work_function`, `shifts`, `drift`; `simulate`, `harmonics`, `spectrum`, `summary`, `layer(name)`, `copy`, `save`, `from_file`, `from_fit` |
| `Simulation` (from `simulate`) | `image` (row 0 at the bottom), `dx`, `size`, `x`, `y`, `extent`; `fft()`, `harmonics()`, `plot()`, `save(folder)` |
| `HarmonicTable` (from `harmonics`) | rows with `kx`, `ky`, `q`, `period`, `angle`, `order`, `kind`, `layers`, `label`, `amplitude`; `filter(...)`, `to_text()`, `to_csv()`, `q_vectors` |

```python
sim = system.simulate(size=100.0, pixels=256)       # Angstrom, pixels per side
sim.plot(kmax=3.0)                                  # image + FFT with the harmonics circled
log_power, kx, ky = sim.fft()                       # k in 1/Angstrom (radians)
table = system.harmonics(min_amplitude=1e-3)
moire = table.filter(kind="cross", order=2)         # second-order moire peaks
print(table.to_text(20)); table.to_csv("harmonics.csv")
```

## Measured images

```python
image = analysis.load("scan.sxm", channel="Z")              # STMImage: .data (row 0 at the bottom), .dx, .meta
image = analysis.load("scan.png", size=127.5)               # screenshot: give the width in Angstrom
peaks = analysis.find_peaks(image, snr=12)                  # PeakTable: kx, ky, q, period, angle, snr
print(peaks.to_text(lattice_columns=True))
best = analysis.search_layer(image, system, "HOPG")         # orientation of a hidden layer
result = analysis.compare(image, system, out="comparison")  # dict: simulation, peaks, assignments, figure
print(analysis.assignments_to_text(result["assignments"]))
log_power, kx, ky = analysis.fourier_power(analysis.level(image.data), image.dx)
```

## Fitting (needs PyTorch)

```python
from mylattice.fitting import fit_image
fitted = fit_image(system, "scan.sxm", out="my_fit", channel="Z", a_range=0.05, angle_range=3.0)
```

## Plots in the style of the paper

`mylattice.plotting` provides `show_image(ax, data, extent)` (blue real-space map with scale bar),
`show_fft(ax, log_power, kx, ky, kmax)` (inverted grey FFT), `mark_harmonics(ax, table, layer_names, kmax)`
(circles coloured by layer and order) and the colour sets `LAYER_COLORS` and `ORDER_COLORS`. The example scripts
in `examples/paper/` use them.

## Low-level interface

`Lattice2D`, `MultiLattice` and `get_density` (the original mylattice interface with independent self and cross
factors per order) are still available: [low_level_api.md](low_level_api.md).
