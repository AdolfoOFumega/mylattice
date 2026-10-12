# Tutorial: from your STM image to the identified moiré and high-order peaks

This tutorial takes about 15 minutes and needs no programming: every step is one command in a terminal.
It uses a sample image that comes with mylattice (`tutorials/data/sample_scan.txt`, a 12.7 × 12.7 nm²
topography of NiBr₂ on HOPG exported from Gwyddion as text). Then repeat it with your own image.

**What you will get:**
- a table that labels every peak of the Fourier transform (FFT) of your image as a primary lattice, a
  moiré peak or a higher-order harmonic, with the combination of wavevectors that produces it;
- a simulated image of the model next to your measurement;
- optionally, refined values of the lattice constants, twist angles and amplitudes.

If you prefer Python to the command line, `tutorial.py` in this folder does the same steps; run it
cell by cell in VS Code, Spyder or Jupyter.

---

## 0. Install (once)

You need Python 3.8 or newer (for example from [Anaconda](https://www.anaconda.com/download)). In a
terminal (Windows: "Anaconda Prompt"):

```bash
git clone https://github.com/AdolfoOFumega/mylattice.git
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

mylattice reads the image and its size (from the `# Width:` line that Gwyddion writes). It levels the
image, computes its FFT and lists the peaks that stand out of the noise:

```
  # |k| (1/A) period (A)  angle  peak/bg   hexagonal: a  angle   square: a  angle
  1    0.8458      7.428   54.5    518.8         8.5775   24.5      7.4283   54.5
  2    0.9047      6.945  112.6    462.3         8.0191   22.6      6.9448   22.6
  3    2.2376      2.808   98.2    433.7         3.2424    8.2      2.8080    8.2
  4    0.8513      7.380  170.1    396.3         8.5222   20.1      7.3805   80.1
  5    2.0737      3.030   37.3    330.8         3.4987    7.3      3.0299   37.3
  6    2.1822      2.879  154.5    309.5         3.3247    4.5      2.8793   64.5
  7    0.2403     26.144   66.2    100.8        30.1890   36.2     26.1445   66.2
  ...
```

The figure `sample_scan_peaks/peaks.png` shows the numbered peaks.

How to read the table:

- **Each line is one pair of peaks at ±k.** `period` is 2π/|k|, and `angle` is the direction of k
  (degrees, counterclockwise from the x axis of the image).
- **The "hexagonal" columns** read the peak as a first-order peak of a triangular or honeycomb lattice.
  They give the lattice constant `a` and the orientation `angle` of that lattice, which you write in the
  system file in step 2. The "square" columns do the same for a square lattice.
- **Peaks 3, 5 and 6** form a hexagon with a ≈ 3.24–3.50 Å and angle ≈ 4.5–8°: the NiBr₂ (bromine)
  lattice. The spread comes from the scan drift of this image; take the average, a ≈ 3.36 Å and
  angle ≈ 6.7°.
- **Peak 7** is a one-dimensional modulation: a stripe of period 26.1 Å whose wavevector points at 66.2°.
- **Peaks 1, 2 and 4** (≈ 7.3 Å) are not a lattice of the sample. They are candidates for moiré peaks,
  which step 3 checks.
- **HOPG (a = 2.46 Å) has no peak of its own.** The substrate is only seen through the moiré.

Your own image: raw Createc (`.dat`) and Nanonis (`.sxm`) files are read directly, with their size; pick
the channel with `--channel` (e.g. `--channel "Z"`, `--channel "Z backward"` or a number). For `.npy`
files, text matrices without header and PNG/JPG screenshots, give the width with `--size` (in Å) or the
length of a burned-in scale bar with `--scale-bar` (in Å). Formats: [docs/image_formats.md](../docs/image_formats.md).

---

## 2. Write a system file

The system file lists the primary lattices of your heterostructure. Start from a template with the
materials you expect (`mylattice materials` lists the database):

```bash
mylattice init my_system.yaml --layer graphite --layer NiBr2
```

Open `my_system.yaml` in any text editor. Every line is commented. Fill in what step 1 told you:

```yaml
name: my NiBr2 on HOPG
layers:
  - name: HOPG
    material: graphite     # a = 2.461 A from the database
    angle: 0.0             # unknown: HOPG is not visible (step 3 finds it)
    amplitude: 0.5
  - name: NiBr2
    material: NiBr2
    a: 3.36                # measured (peaks 3, 5, 6); overrides the database value
    angle: 6.7
    amplitude: 1.0
  - name: stripe
    type: stripe
    a: 26.1                # peak 7: period
    angle: 66.2            # peak 7: direction of the wavevector
    amplitude: 0.1
model:
  order: 3                 # products of up to 3 lattice waves
  beta: 1.0
  gamma: 1.0
  z: 2.0
```

Each layer has an `amplitude`: how strongly it appears in the image. The model parameters are:

| parameter | meaning |
|---|---|
| `order` | highest order of the products of the lattice waves |
| `beta` | strength of the nonlinear response, which sets how fast the higher orders decrease |
| `gamma` | weight of the moiré (cross) terms |
| `z` | effective tip–sample distance of the vacuum decay |

The starting values above are fine: positions of peaks depend only on the geometry, not on these
parameters. All keys are described in [docs/system_file.md](../docs/system_file.md).

Look at your model alone:

```bash
mylattice simulate my_system.yaml
```

This writes `my_system_simulation/` with the following files:

| file | content |
|---|---|
| `simulation.png` | image and FFT, with the harmonics circled by order |
| `simulation_harmonics.csv` | every Fourier peak of the model |
| `simulation_image.txt` | the image, which opens in Gwyddion |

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
 ...
Best: set `angle: 12.00` for HOPG in my_system.yaml, then run `mylattice compare`.
```

Two orientations explain the peaks almost equally well. This is the moiré twin: a second substrate
orientation that produces the same moiré peaks with the visible lattice. Only other information can
decide between them, such as an image where HOPG is visible, or the known growth orientation. Here we
take 12°.

Add `--a-range 0.03` to search the lattice constant as well (±3 %).

Write `angle: 12.0` for HOPG in `my_system.yaml`.

---

## 4. Identify every peak

```bash
mylattice compare my_system.yaml data/sample_scan.txt
```

```
  # period (A)  angle  peak/bg order kind          origin
  1      7.428   54.5    518.8     2 cross         HOPG(1,0) + NiBr2(-1,0)
  2      6.945  112.6    462.3     2 cross         HOPG(0,-1) + NiBr2(0,1)
  3      2.808   98.2    433.7     1 first order   NiBr2(0,-1)
  ...
  7     26.144   66.2    100.8     1 first order   stripe(1,0)
  8      3.636  118.0     95.6     3 cross         HOPG(1,0) + NiBr2(-1,-1)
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

The `origin` column gives the combination of reciprocal-lattice vectors behind each peak:
`NiBr2(n1,n2)` stands for n1·b1 + n2·b2 of NiBr₂. Peaks 1, 2 and 4 are the moiré of HOPG and NiBr₂:
`HOPG(1,0) + NiBr2(-1,0)` = g(HOPG) − g(NiBr₂). Peaks 8–13 are third-order moiré harmonics.

`sample_scan_comparison/comparison.png` shows the measurement and its FFT with the harmonics of the
model circled (first order by lattice, then g₂ green, g₃ yellow, …), the simulation on the same field
of view, and any unexplained peak as a red cross. `assignment.csv` has the table for a spreadsheet.

**When peaks stay unassigned:**

| possible cause | what to do |
|---|---|
| a lattice, CDW or superstructure is missing | add it to the system file; superstructures of a layer are one line, see the template |
| the order is too low | raise `order` to 4 or 5 |
| the geometry is not accurate enough | refine it with step 5 |
| the peak is not a periodicity of the sample | defects, tip artifacts or a scan-line streak; check it in the image |

---

## 5. Refine the parameters (optional, needs PyTorch)

```bash
mylattice fit my_system.yaml data/sample_scan.txt
```

The fit starts from your system file and adjusts everything at once, so that the model reproduces both
the image and its FFT:
- the lattice constants (within ±5 %) and the angles (within ±3°);
- the amplitudes, beta, gamma and z;
- the registry (translation) of every lattice and the scan drift.

It runs on a normal computer and takes about one minute:

```
  HOPG         honeycomb   a = 2.4189 A, angle =   11.205 deg, A = 0.5974
  NiBr2        triangular  a = 3.3601 A, angle =    6.650 deg, A = 1
  stripe       stripe      a = 26.5953 A, angle =   64.786 deg, A = 0.07694
  HOPG / NiBr2: twist -4.555 deg, longest moire period 7.27 A at 52.7 deg
agreement: real-space correlation 0.883, log-FFT correlation 0.974
```

The sample image was synthesized with known parameters (`data/sample_scan_truth.yaml`). Compared with
them, the fit recovers the hidden HOPG lattice to 0.02 % (2.4189 against 2.4185 Å) and 0.03°.

The refined model is in `sample_scan_fit/fitted_system.yaml`, a system file you can use with
`simulate` and `compare`.

**Lattice constants are in the units of your image.** If the scanner calibration is off by a few
percent, all lattice constants are off by the same factor. Calibrate with a lattice you know: here
2.461 Å / 2.4189 Å = 1.017.

**Which values to trust:**
- **Geometry** (lattice constants, angles, periods): reliable.
- **Amplitudes, beta, gamma and z:** describe the relative intensities of the peaks. They are only
  partly independent of each other (only beta × amplitude is fixed by the image). From a rendered
  PNG/JPG, whose colour scale is unknown, they are qualitative.
- **Real-space correlation:** limited by noise and defects. It is not 1 even for a perfect model.

---

## 6. Going further

- **Python:** `tutorial.py` repeats these steps with the Python interface, which is useful for many
  images or for custom figures. See [docs/python_api.md](../docs/python_api.md).
- **Examples from the paper:** [examples/paper/](../examples/paper/) reproduces the calculations of
  the manuscript (Fig. 1, NiBr₂/HOPG, SnTe/NbSe₂, TaSe₂/HOPG, the Supplementary figures).
- **Neural networks** ([docs/ml_inference.md](../docs/ml_inference.md)) instead of `fit`:
  - for many images of the same system;
  - when no good starting point is known;
  - when you need calibrated uncertainties.

  They need a GPU for training: a few hours once per system, then about half an hour per image.
- **The physics of the model:** [docs/model.md](../docs/model.md).
