# Image formats

`mylattice peaks/search/compare/fit` and `mylattice.analysis.load` read the following formats. Images keep their
orientation: the first row of the file is the top of the displayed image, unless stated otherwise.

| format | extension | size of the image | channel |
|---|---|---|---|
| Nanonis | `.sxm` | from the file (`--size` overrides it) | index or name: `--channel Z`, `--channel "Z backward"`, `--channel 0` |
| Createc | `.dat` | from the file (piezo calibration; `--size` overrides it) | index: 0 topography forward, then the other channels (see below) |
| text matrix (Gwyddion, WSxM "export as text") | `.txt`, `.asc`, `.csv` | from a Gwyddion `# Width: 35.0 nm` header line (units m, mm, µm, nm, Å, pm), else `--size` | – |
| NumPy array | `.npy` | `--size` | – |
| NumPy archive with `data` and `dx` (Å per pixel; row 0 at the bottom) | `.npz` | from the file | – |
| screenshot / figure | `.png`, `.jpg`, `.tif`, `.bmp` | `--size`, or `--scale-bar` (length of a burned-in scale bar, Å) | – |

## Notes

- **Raw data first.** Raw files (`.sxm`, `.dat`, exported matrices) are preferred over screenshots. A
  rendered PNG/JPG has to be converted back from its colour scale, and its intensities pass through an
  unknown display nonlinearity. Its peak positions are fine; its amplitudes are only qualitative.
- **Screenshots** are converted back to heights by following the colours of the image from dark to bright
  (`--colormap luminance`, the default, works for any colour map monotonic in brightness). For maps that are
  not, give the matplotlib name: `--colormap viridis`. Crop away colour bars, labels and annotations before
  loading.
- **Createc** `.dat` files with forward and backward scans store all forward channels first. For example,
  with topography, current and lock-in selected: 0 topography forward, 1 current, 2 dI/dV forward,
  3 topography backward, 4 current backward, 5 dI/dV backward.
- **Nanonis** backward scans are flipped to the forward orientation. The rows follow the scan direction
  (`SCAN_DIR`), so that the image appears as in the Nanonis viewer.
- **Calibration.** The size stored in raw files comes from the piezo calibration, which can be off by a few
  percent. Use `--size` with a value calibrated on a known lattice, or calibrate the fitted lattice constants
  afterwards.
- **Rectangular images** are fine. Simulations use a square field of view of the same width.
- **Other formats.** Export them from Gwyddion as text (File → Save As → ASCII data matrix, with the header),
  or load the array yourself in Python and save it with `numpy.save`.

The Nanonis reader was written from the published file specification and tested on synthetic files. If an
image looks mirrored or a channel is missing, please report it, with the file if possible.
