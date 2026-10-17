# Frequently asked questions

**`mylattice: command not found`.**
Install the package in the Python environment you are using (`pip install .` in the mylattice folder), or run
`python -m mylattice ...`. With conda, activate the environment first.

**An error message is not clear.**
Run the command with `--debug` before the command name (`mylattice --debug compare ...`) to see the full
Python traceback. Please report it with the file if possible.

**How reliable are the uncertainties of `fit`?**
They are Laplace estimates (`report.json`, `laplace_std`) and are lower bounds, because they ignore model
errors and correlated noise. On the sample image of the tutorial the real errors are several times larger.
Calibrated uncertainties come from the neural networks ([ml_inference.md](ml_inference.md)), or from fits of
several images or crops of the same sample.

**My image is loaded upside down or mirrored.**
Use `--origin lower` if the first row of your file is the bottom of the scan. Peak positions and periods do
not depend on it. Angles and chirality do: with a mirrored image, every angle changes sign.

**The lattice constants come out a few percent off.**
They are in the units of your image, which carry the scanner calibration. Calibrate with a lattice of known
constant (e.g. HOPG 2.461 Å, or the atoms of your film): multiply all lengths by a_known / a_measured. Or give
the calibrated width with `--size`.

**`peaks` finds too many or too few peaks.**
Lower `--snr` (default 12) to find weaker peaks, or raise it to keep only the clear ones. Close to k = 0 the
slow background and defects dominate; scan-line streaks along kx = 0 are ignored.

**Many measured peaks stay "unassigned".**
The usual causes, in order:
1. A layer or a CDW/superstructure is missing from the system file.
2. The `order` is too low.
3. The geometry is not accurate enough: run `search` for the uncertain layer, or `fit`.
4. The peak is not a periodicity of the sample: defects, double tips, a tip change or the scan drift.

Look at the red crosses in `comparison.png`.

**`search` gives two orientations with almost the same score.**
A lattice that is seen only through the moiré can have a twin orientation that produces the same moiré peaks.
Decide with other information: an image where the lattice is visible, a larger field of view, or the known
growth orientation.

**What do beta, gamma and z mean physically? Can I trust their values?**
See [model.md](model.md). The geometry (lattice constants, angles, periods) is robust. β, the amplitudes and z
are partly degenerate:
- only β × amplitude is fixed by the image;
- z trades off against β.

For quantitative values use raw data, not screenshots, and preferably the neural-network inference, which gives
uncertainties.

**`fit` ends far from the image.**
The starting point must be close: within a few percent in the lattice constants and a few degrees in the
angles. Check it with `compare` first. Then try:
- widening `--a-range` and `--angle-range`;
- fixing the geometry (`--fix-geometry`) to fit the amplitudes only.

For poor starting points, use the neural networks ([ml_inference.md](ml_inference.md)).

**My system has a lattice type that is not in the list.**
`triangular`, `honeycomb`, `square`, `rectangular` and `stripe` cover most cases. For other lattices use the
low-level interface (`Lattice2D(lattice_type="none", a1=..., a2=..., basis=...)`, see
[low_level_api.md](low_level_api.md)).

**How do I cite mylattice?**
See `CITATION.cff` and the paper *Machine-learning inference of high-order moiré modulations in van der Waals heterostructures*.
