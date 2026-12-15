# The interactive platform (GUI)

`mylattice-gui` opens mylattice in your web browser: define a heterostructure, explore the model with sliders,
load a scan and infer its parameters with a trained network, and train new networks on a computer cluster. It
runs on your own computer (nothing is sent anywhere), on Linux, Windows and macOS.

<p align="center"><img src="images/gui_explore.png" width="760" alt="Explore page: model parameters, simulated STM image and FFT with the harmonics circled"></p>

## Install and start

In the mylattice folder (see the [README](../README.md) for Python and git):

```bash
pip install ".[gui]"            # the platform: system, exploration, scan loading
pip install ".[gui,ml]"         # also the network inference and training (installs PyTorch)
mylattice-gui                   # opens http://localhost:5006/mylattice in your browser
```

PyTorch is large; on a computer without an NVIDIA GPU install its CPU version first (smaller and faster to
install): `pip install torch --index-url https://download.pytorch.org/whl/cpu`, then `pip install ".[gui,ml]"`.

Options: `mylattice-gui --port 5010` (another port), `--no-browser` (start the server only; open the printed
address yourself). Stop it with Ctrl+C in the terminal. The page is served only to this computer.

In a Jupyter notebook:

```python
from mylattice import gui
gui.notebook()             # once
gui.app()                  # the whole platform in the notebook
gui.explore(system)        # only the exploration of a Heterostructure
```

## The workflow

Every control has a short explanation: hover over it or over its (i) icon. Each page starts with a "How to use"
card.

### 1 · System

A new session starts with a single triangular lattice (a = 3 Å). Edit it, add layers or load one of the examples.
Define the primary lattices of your heterostructure, one card per layer:
- **database material**: lattice type and nominal lattice constant from the 2D materials database (change `a` to
  the value measured in your scan, e.g. to correct the scanner calibration). Dichalcogenides are listed with their
  polytype: 1H (trigonal prismatic, the layers of 2H crystals: NbSe2-1H, TaS2-1H, MoS2-1H, ...), 1T (octahedral:
  TaS2-1T, TiSe2-1T, PtSe2-1T, ...) and the distorted 1T′/Td (MoTe2-1T′, WTe2-Td);
- **custom lattice**: triangular, honeycomb, square or rectangular, with your lattice constants;
- **stripe**: a one-dimensional modulation of a given period (stripe orders, unidirectional CDWs);
- **superstructure (CDW) of another layer**: 2×2, 3×3, 4×4, √3×√3 R30°, √7, √13 (the star-of-David CDW of
  1T-TaS₂/TaSe₂), a unidirectional n×1 stripe (as the 3×1 CDW of strained NbSe₂) or a custom scale and rotation; it
  follows the geometry of its parent.

<p align="center"><img src="images/gui_system.png" width="720" alt="System page: layer cards, examples, scan and display settings"></p>

Angles are counterclockwise from the x axis of the image. The examples load the systems of the paper (NiBr₂/HOPG,
SnTe/NbSe₂, TaSe₂/HOPG, the Fig. 1 bilayer) and common heterostructures (twisted bilayer graphene, graphene/hBN,
MoS₂/WSe₂). Below the layers: the scan size and pixels, the order N of the model, and the colormaps (paper style by
default: Blues_r for real space, inverted grey for the FFT). **Save system** writes a YAML file that the command line
(`mylattice simulate my_system.yaml`) and Python (`Heterostructure.from_file`) read as well.

### 2 · Explore

Set **β** (nonlinearity), **γ** (coupling of the cross terms), **z** (vacuum decay) and the amplitudes by hand.
- **Static**: the angles of all layers; the simulated image and its FFT with every harmonic circled (first order per
  layer, higher orders by colour; hover a circle for its origin, click the legend to hide a group); the twist and
  moiré period of every pair; the table of Fourier peaks (row spacing d = 2π/|q| of each peak and, for the
  first-order peaks, the lattice constant: a = 2d/√3 for hexagonal lattices, whose rows are √3/2 a apart; for
  HOPG d = 2.13 Å, a = 2.46 Å). The moiré period is the distance between equivalent stackings; its FFT peak lies at
  the row spacing, √3/2 of it for two hexagonal lattices; downloads (figure in the style of the paper as PNG/SVG,
  data, harmonics, a Python script).
- **Dynamic (one angle)**: choose a layer and drag its angle (or press play): the image and the FFT follow in real
  time (a fast preview while dragging, full resolution when you release). *Keep this angle* stores it in the system.
- **Rotate together** (under the angles, for both views): tick two or more layers and they turn as one: changing the
  angle of one of them rotates the others by the same amount, so that their relative angles stay fixed (e.g. a
  twisted bilayer rotated as a whole against its substrate).

<p align="center"><img src="images/gui_dynamic.png" width="720" alt="Dynamic view: angle slider and live STM image and FFT"></p>

### 3 · Inference

- **Data**: choose your scan (Createc .dat, Nanonis .sxm, Gwyddion/WSxM text, .npy/.npz, or a PNG/JPG with its
  width), or type its path. Raw files keep their channels (pick Z forward/backward, current, …), scan size, bias and
  setpoint. The scan is levelled. Nothing is inferred yet: its FFT shows the harmonics *predicted* by your system of
  step 1 (circles; check that the first-order circles sit near the strongest peaks) and the peaks *detected* in the
  scan (crosses), each with the nearest predicted harmonic. The examples are the systems fitted in the paper and their
  synthetic scans are simulated from them, so there circles and peaks coincide by construction.
  When the scan is larger than the region to analyse, a dashed square shows that region: its side is the scan size of
  page 1 (as set by an example or by you), or the field of view of the network once you choose one. Drag it, or type
  its centre, to a clean area: *Run network*, *Refine* and *No network: refine my system* use that region (for the
  whole scan without a network, set the scan size of page 1 to that of the scan). The FFT and the peaks of this tab are
  those of the whole scan.
  **Set my system from these peaks** reads the lattice constant and angle of every layer whose first-order peaks (or
  those of its CDW) are in the scan, and orients the hidden layers from the moiré (*Undo* goes back); then refine it
  without a network (*No network: refine my system*) or run a network.

  <p align="center"><img src="images/gui_data.png" width="720" alt="Data tab: levelled scan, FFT with the harmonics of the system and the detected peaks"></p>
- **Network**: the trained networks found on this computer, with whether each fits your scan (field of view, pixel
  size) and your system (lattice types). The networks of the paper are on [Zenodo](https://doi.org/10.5281/zenodo.25234341): unpack
  them into `Documents/mylattice/networks` (found automatically), or add the folder where they are once; it is
  remembered. Networks marked *test only*
  come from a pilot training and are not accurate. *Use its
  lattices as my system* makes step 1 match a network. No network fits? Train one, or *refine my system* directly.

  <p align="center"><img src="images/gui_network.png" width="720" alt="Network tab: networks found and their compatibility"></p>
- **Train a network**: see below.
- **Results**: *Run network* estimates every parameter within seconds; *Refine* (1–2 minutes) fits the model to the
  scan from that estimate, as in the paper, with calibrated 68 % intervals. The page shows the scan, the
  reconstruction or the residual, the FFT of each with the harmonics circled, and the table of parameters (lattice
  constants, orientations, twists, amplitudes, β, γ, z, moiré periods). *Open the model in Explore* continues from
  the result; *All results* downloads the files of `mylattice-ml infer`. The FFT of the residual has the grey scale of
  the scan's FFT: the peaks that the model explains fade, and what remains is noise, scan lines, defects, misfit or
  modulations that are not in the model.

  <p align="center"><img src="images/gui_results.png" width="720" alt="Results tab: scan, reconstruction and both FFTs with the inferred harmonics circled"></p>

## Training on a cluster

A network is trained once per system (lattice types, order) and field of view. Training needs a GPU for several
hours, so the platform submits it to a computer cluster through SSH and Slurm, follows it and downloads the result
into your networks folder.

1. **SSH key**: the computer running the GUI must log in to the cluster without a password prompt. Create a key
   (`ssh-keygen`) and copy it (`ssh-copy-id user@cluster`); check with `ssh user@cluster` in a terminal. From
   outside the university network you may need the VPN, or a gateway in the profile (`proxy_jump`, e.g.
   `kosh.aalto.fi` for Triton). Windows 10/11 include OpenSSH (Settings → Apps → Optional features).
2. **Profile**: in *Train a network → Cluster profiles*, adapt a preset (Triton at Aalto, or a generic Slurm
   cluster): host, the remote folder for the trainings, the setup lines that activate Python there, and the GPU and
   CPU partitions. *Save the profiles* (kept in your user configuration folder).
3. **Environment (once)**: *Set up the environment* submits a short Slurm job that creates the Python environment
   on the cluster (`create_env` lines of the profile). Your mylattice version is copied to the cluster with every
   training, so the cluster always runs the same code.
4. **Submit**: choose the training length (*standard*: the networks of the paper, several hours; *quick*: about
   four times faster; *pilot*: minutes, to test the chain), the prior ranges and the field of view (that of your
   loaded scan, or the scan size of step 1), and press *Submit the training*. The cluster runs one GPU job (training
   and evaluation) and then a few CPU jobs that calibrate the uncertainties of the refinement.
5. **Follow and download**: the table of trainings refreshes every two minutes. When the state is *done*, press
   *Download the network*: it appears in the Network tab.

<p align="center"><img src="images/gui_training.png" width="720" alt="Train a network: where, the network, the list of trainings"></p>

The same from a terminal: `mylattice-ml cluster profiles | test PROFILE | setup PROFILE | submit PROFILE --config
net.yaml | status | fetch NAME | cancel NAME`. A network can also be trained on this computer (*Train on: this
computer*), which is practical only with a GPU.

## Troubleshooting

| problem | what to do |
|---|---|
| the browser does not open | open the address printed in the terminal (e.g. http://localhost:5006/mylattice) |
| "address already in use" | another program uses the port: `mylattice-gui --port 5010` |
| the inference tabs say PyTorch is missing | `pip install ".[gui,ml]"` (CPU version: see Install) |
| a large file does not upload | type its path in the Data tab instead of choosing it (no size limit) |
| a scan "is smaller than the field of view of the network" | train a network for your scan size, or refine your system directly |
| SSH: permission denied (publickey) | set up the SSH key (step 1 of the cluster section) |
| SSH: timed out | VPN of your university, or a `proxy_jump` gateway in the profile |
| `ImportError: ... libstdc++ ... CXXABI` when importing torch first (conda on older Linux) | import matplotlib (or mylattice) before torch, or install torch from conda-forge |
| the page is slow at high order or many pixels | lower the pixels (System) or the order; the Dynamic view previews at lower resolution while dragging |

## For developers

The platform is the package `mylattice.gui` (Panel and Bokeh): `state.py` (the shared state of a session),
`views.py` (image panels with harmonic circles), `workers.py` (computations in threads, plot updates under the
document lock), `help.py` (all tooltips and help texts) and one module per page in `pages/`. The computations it
uses are the library functions documented in [python_api.md](python_api.md): `Heterostructure`, `mylattice.io`,
`mylattice.ml.api` (in-memory inference), `mylattice.ml.networks` (registry and compatibility),
`mylattice.ml.builder` (network configurations) and `mylattice.ml.cluster` (training on clusters). Tests:
`tests/test_gui.py`.
