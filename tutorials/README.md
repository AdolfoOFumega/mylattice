# Tutorial: from your STM image to the identified moiré and high-order peaks

This tutorial takes about 15 minutes and needs no programming: every step is one command in a terminal.
It uses a sample image that comes with mylattice, `tutorials/data/sample_scan.txt`:
- a 12.7 × 12.7 nm² topography of NiBr₂ on HOPG, in the text format that Gwyddion exports;
- synthetic: it was simulated with known parameters (`data/sample_scan_truth.yaml`) and realistic STM
  artifacts (noise, scan-line offsets, 8-bit quantization, a 4 % scan drift), so you can check the results.

Afterwards, repeat the steps with your own image.

**What you will get:**
- a table that labels every peak of the Fourier transform (FFT) of your image as a primary lattice, a moiré
  peak or a higher-order harmonic, with the combination of wavevectors that produces it;
- a simulated image of the model next to your measurement;
- optionally, refined values of the lattice constants, twist angles and amplitudes.

If you prefer buttons, start the interactive platform with `mylattice-gui` (docs/gui.md). For a pedagogical tour of the model and of the Python interface, open the notebook `mylattice_tutorial.ipynb` in this folder.

If you prefer Python to the command line, `tutorial.py` in this folder does the same steps. Run it cell by cell
in VS Code or Spyder (the `# %%` lines are cells), or all at once with `python tutorial.py`.

---

## 0. Install (once)

You need Python 3.10 or newer (for example from [Miniforge](https://github.com/conda-forge/miniforge) or [Anaconda](https://www.anaconda.com/download)). Get mylattice:
- with git: `git clone https://github.com/AdolfoOFumega/mylattice.git`;
- or download it as a ZIP from the GitHub page ("Code" → "Download ZIP") and unpack it.

Then, in a terminal (Windows: "Anaconda Prompt"):

```bash
cd mylattice
pip install .                # simulate, peaks, search, compare
pip install ".[ml]"          # optional: also `mylattice fit` and the neural networks (installs PyTorch)
mylattice --version
```

Every command explains its options with `--help`, for example `mylattice compare --help`.

---

## 1. Look at the peaks of your image

```bash
cd tutorials
mylattice peaks data/sample_scan.txt
```

mylattice reads the image and its size (from the `# Width:` line that Gwyddion writes). It levels the image,
computes its FFT and lists the peaks that stand out of the noise:

```
  # |k| (1/A) period (A)  angle  peak/bg   hexagonal: a  angle   square: a  angle
  1    0.8458      7.428   54.5    518.8         8.5775   24.5      7.4283   54.5
  2    0.9047      6.945  112.6    462.3         8.0191   22.6      6.9448   22.6
  3    2.2376      2.808   98.2    433.7         3.2424    8.2      2.8080    8.2
  4    0.8513      7.380  170.1    396.3         8.5222   20.1      7.3805   80.1
  5    2.0737      3.030   37.3    330.8         3.4987    7.3      3.0299   37.3
  6    2.1822      2.879  154.5    309.5         3.3247    4.5      2.8793   64.5
  7    0.2403     26.144   66.2    100.8        30.1890   36.2     26.1445   66.2
  8    1.7281      3.636  118.0     95.6         4.1984   28.0      3.6360   28.0
  ...
```

The figure `sample_scan_peaks/peaks.png` shows the image and its FFT with the peaks numbered as in the table.

**How to read the table:**
- **Each line is one pair of peaks at ±k.** `period` is 2π/|k| (Å). `angle` is the direction of k, in
  degrees counterclockwise from the x axis of the image, between 0 and 180. `peak/bg` is how far the peak
  rises above the background.
- **Converting to lattice values.** The "hexagonal" columns read the peak as a first-order peak of a
  triangular or honeycomb lattice and give its lattice constant `a` and orientation `angle`; these are the
  values you write in the system file. The "square" columns do the same for a square lattice.

**What is in this image:**
- **Peaks 3, 5 and 6: the NiBr₂ lattice.** A lattice gives three pairs of peaks of almost the same |k|,
  60° apart; here a ≈ 3.24–3.50 Å, angle ≈ 4.5–8°. The spread comes from the scan drift of this image. Take
  the average: a ≈ 3.36 Å, angle ≈ 6.7°.
- **Peak 7: a stripe.** A one-dimensional modulation gives a single pair of peaks with no partners at
  ±60°. Here the period is 26.1 Å and the wavevector points at 66.2°.
- **Peaks 1, 2 and 4: candidates for moiré peaks.** These are another hexagon of peaks (6.9–7.4 Å) that does
  not match any lattice of the sample. Step 4 checks them.
- **HOPG (a = 2.46 Å) has no peak of its own.** The substrate is only seen through the moiré.

**Your own image:**
- **Raw files** from Createc (`.dat`) and Nanonis (`.sxm`) are read directly, with their size. Pick the
  channel with `--channel`, e.g. `--channel "Z"`, `--channel "Z backward"` or a number.
- **Files without a size** (`.npy`, text matrices without header, PNG/JPG screenshots): give the width with
  `--size` (in Å: 12.75 nm is `--size 127.5`), or the length of a burned-in scale bar with `--scale-bar` (in Å).

All formats: [docs/image_formats.md](../docs/image_formats.md).

---

## 2. Write a system file

The system file lists the primary lattices of your heterostructure. Start from a template with the materials
you expect (`mylattice materials` lists the database). `HOPG=graphite` names the layer "HOPG" and takes the
lattice of graphite from the database:

```bash
mylattice init my_system.yaml --layer HOPG=graphite --layer NiBr2
```

Open `my_system.yaml` in any text editor; every line is commented. Fill in what step 1 told you:
- for NiBr₂, add `a: 3.36` and set `angle: 6.7` and `amplitude: 1.0`;
- for HOPG, set `amplitude: 0.5` and leave `angle: 0.0` for now;
- add the stripe as a third layer (a commented example is in the template).

The `layers` part then reads:

```yaml
layers:
  - name: HOPG
    material: graphite     # a = 2.461 A from the database
    angle: 0.0             # unknown: HOPG is not visible (step 3 finds it)
    amplitude: 0.5
  - name: NiBr2
    material: NiBr2
    a: 3.36                # measured (peaks 3, 5, 6); overrides the database value (3.70 A)
    angle: 6.7
    amplitude: 1.0
  - name: stripe
    type: stripe
    a: 26.1                # peak 7: period
    angle: 66.2            # peak 7: direction of the wavevector
    amplitude: 0.1
```

**Why `a: 3.36` and not the database value.** The database gives nominal lattice constants from the
literature, here 3.70 Å for bulk NiBr₂. In an image the lattice constants also carry the scanner calibration
and the strain of the film, so always use the values you measured.

**What the other numbers mean.** Each layer has an `amplitude`: how strongly it appears in the image. The
template also has a `model:` section:

| parameter | meaning |
|---|---|
| `order` | highest order of the products of the lattice waves |
| `beta` | strength of the nonlinear response, which sets how fast the higher orders decrease |
| `gamma` | weight of the moiré (cross) terms |
| `z` | effective tip–sample distance of the vacuum decay |

Its starting values are fine: the positions of the peaks depend only on the geometry. All keys are described
in [docs/system_file.md](../docs/system_file.md). A typo in a key is reported as an error.

Look at your model alone:

```bash
mylattice simulate my_system.yaml
```

This writes `my_system_simulation/` with the following files:

| file | content |
|---|---|
| `simulation.png` | image and FFT, with the harmonics circled by order |
| `simulation_harmonics.csv` | every Fourier peak of the model (opens in a spreadsheet) |
| `simulation_image.txt` | the image as a text matrix (opens in Gwyddion) |
| `simulation_image.npy` | the same image for Python |
| `simulation_system.yaml` | the parameters |

---

## 3. Find a lattice that is not visible (here: the substrate)

The orientation of HOPG is unknown because only its moiré with NiBr₂ is visible. `search` tries every
orientation of one layer and keeps the one whose harmonics explain the most measured peaks:

```bash
mylattice search my_system.yaml data/sample_scan.txt --layer HOPG
```

```
 # angle (deg)    a (A)  score  explained peaks
 1       12.00   2.4610  0.958  13 of 14
 2       41.10   2.4610  0.957  13 of 14
 3       40.00   2.4610  0.915  12 of 14
 ...
Best: set `angle: 12.00` for HOPG in my_system.yaml, then run `mylattice compare`.
```

**Two orientations, 12.0° and 41.1°, explain the peaks almost equally well.** This is the moiré twin: a second
substrate orientation that produces the same moiré peaks with the visible lattice. Only other information
can decide between them, such as an image where HOPG is visible, or the known growth orientation. Here we take
12°; step 5 gives 11.2°.

**Keep the lattice constant fixed.** `search` can also scan it (`--a-range 0.03` for ±3 %). With both free,
many combinations explain the peaks, and the answer often ends at the edge of the range, which `search`
reports as a warning. Search the angle with the database lattice constant, and let `fit` refine both.

Write `angle: 12.0` for HOPG in `my_system.yaml`.

---

## 4. Identify every peak

```bash
mylattice compare my_system.yaml data/sample_scan.txt
```

```
  # period (A)  angle  peak/bg order kind          origin
  1      7.428   54.5    518.8     2 cross         HOPG(1,0) + NiBr2(-1,0)
  2      6.945  112.6    462.3     2 cross         HOPG(0,1) + NiBr2(0,-1)
  3      2.808   98.2    433.7     1 first order   NiBr2(0,1)
  4      7.380  170.1    396.3     2 cross         HOPG(-1,1) + NiBr2(1,-1)
  5      3.030   37.3    330.8     1 first order   NiBr2(1,0)
  6      2.879  154.5    309.5     1 first order   NiBr2(-1,1)
  7     26.144   66.2    100.8     1 first order   stripe(1,0)
  8      3.636  118.0     95.6     3 cross         HOPG(-1,0) + NiBr2(1,1)
  ...
 14      3.080   11.8     17.0     -               unassigned

13 of 14 measured peaks explained by the model.
```

Every measured peak gets an `order` and a `kind`:

| order / kind | what the peak is |
|---|---|
| order 1, first order | a primary lattice |
| order ≥ 2, self harmonic | a harmonic of one lattice: a Bragg peak of a higher Brillouin zone |
| order ≥ 2, cross | interference between lattices: moiré and higher-order mixed peaks |

The `origin` column gives the combination of reciprocal-lattice vectors behind each peak: `NiBr2(n1,n2)` stands
for n1·b1 + n2·b2 of NiBr₂. Peaks 1, 2 and 4 are the moiré of HOPG and NiBr₂: `HOPG(1,0) + NiBr2(-1,0)` =
g(HOPG) − g(NiBr₂). Peaks 8–13 are third-order moiré harmonics.

`sample_scan_comparison/comparison.png` shows four panels:
- the measurement;
- its FFT with the harmonics of the model circled (first order by lattice, then g₂ green, g₃ yellow, …), with
  any unexplained peak as a red cross;
- the simulation on the same field of view;
- the FFT of the simulation.

`assignment.csv` has the table for a spreadsheet.

**When peaks stay unassigned:**

| possible cause | what to do |
|---|---|
| a lattice, CDW or superstructure is missing | add it to the system file; superstructures of a layer are one line, see the template |
| the order is too low | raise `order` to 4 or 5 |
| the geometry is not accurate enough | refine it with step 5 (peak 14 is explained after the fit) |
| the peak is not a periodicity of the sample | defects, tip artifacts or a scan-line streak; check it in the image |

---

## 5. Refine the parameters (optional, needs PyTorch)

```bash
mylattice fit my_system.yaml data/sample_scan.txt
```

The fit starts from your system file and adjusts everything at once, so that the model reproduces both the image
and its FFT:
- the lattice constants (within ±5 %) and the angles (within ±3°);
- the amplitudes, beta, gamma and z;
- the registry (translation) of every lattice and the scan drift.

It runs on a normal computer and takes about one minute:

```
  model: order N = 3, beta = 3.203, gamma = 0.9055, z = 4.137 A (vacuum decay on)
  HOPG         honeycomb   a = 2.4189 A, angle =   11.205 deg, A = 0.601
  NiBr2        triangular  a = 3.3601 A, angle =    6.650 deg, A = 1
  stripe       stripe      a = 26.5945 A, angle =   64.784 deg, A = 0.07751
  NiBr2 rotated by -4.555 deg relative to HOPG: longest moire period 7.27 A (wavevector at 52.7 deg)
agreement: real-space correlation 0.883, log-FFT correlation 0.974
```

Your last digits may differ slightly: the refinement is not bit-for-bit reproducible across computers.

**Compared with the true parameters** of the sample (`data/sample_scan_truth.yaml`):
- the fit recovers the hidden HOPG lattice to 0.02 % (2.4189 against 2.4185 Å) and to 0.03°;
- NiBr₂ and the stripe are recovered as well;
- the twist of NiBr₂ relative to HOPG is −4.555°.

The refined model is in `sample_scan_fit/fitted_system.yaml`, a system file you can use with `simulate` and
`compare`. Its `drift` line describes the scan distortion of this image; remove it (and `shifts`) to compare
the model with other images.

**Lattice constants are in the units of your image.** If the scanner calibration is off by a few percent, all
lattice constants are off by the same factor. Calibrate with a lattice you know: here 2.461 Å / 2.4189 Å = 1.017.

**Which values to trust:**
- **Geometry** (lattice constants, angles, periods): reliable.
- **Amplitudes, beta, gamma and z:** describe the relative intensities of the peaks, but are only partly
  independent. Only beta × amplitude is fixed by the image, and z trades off against beta: here beta comes
  out 3.2, against 5.5 in the true parameters. From a rendered PNG/JPG, whose colour scale is unknown, they
  are qualitative.
- **Uncertainties in `report.json`:** lower bounds.
- **Real-space correlation:** limited by noise and defects. It is not 1 even for a perfect model.

---

## 6. Going further

- **Python:** `tutorial.py` repeats these steps with the Python interface, which is useful for many images or
  custom figures. See [docs/python_api.md](../docs/python_api.md).
- **Examples from the paper:** [examples/paper/](../examples/paper/) reproduces the calculations of the
  manuscript (Fig. 1, NiBr₂/HOPG, SnTe/NbSe₂, TaSe₂/HOPG, the Supplementary figures).
- **Neural networks** ([docs/ml_inference.md](../docs/ml_inference.md)) instead of `fit`:
  - for many images of the same system;
  - when no good starting point is known;
  - when you need calibrated uncertainties.

  They need a GPU for training (a few hours, once per system and field of view; the GUI submits it to a
  computer cluster); then each image takes seconds (network) to 1-2 minutes (with the refinement) on a CPU.
- **The physics of the model:** [docs/model.md](../docs/model.md).
