# mylattice

**Identify moiré and high-order modulations in STM images of van der Waals heterostructures.**

When several periodicities coexist in a heterostructure, the Fourier transform (FFT) of an STM image contains
many more peaks than the lattices themselves:
- moiré peaks between the lattices;
- harmonics of each lattice;
- satellites that mix all of them.

mylattice models the image as nonlinear combinations of the plane waves of the primary lattices (atomic
lattices, charge density waves, stripe orders). It tells you which combination produces each peak, and fits
the model to your measurement. It accompanies the paper *Machine-learning inference of high-order moiré
modulations in van der Waals heterostructures*.

- **For experimentalists:** an interactive platform in your web browser (`mylattice-gui`): define your
  heterostructure from a database of 2D materials, explore the model with sliders, load your raw scan (Nanonis,
  Createc, Gwyddion export or even a screenshot) and get every FFT peak labelled with its order and origin, or all
  parameters inferred by a neural network. The same is available as short commands and in Python.
- **Physics:** the model of the paper, with the exact Fourier spectrum of every order and the vacuum
  (tip–sample) decay of every harmonic.
- **Automatic inference:** a gradient fit on a normal computer, or the neural networks of the paper, which also
  give calibrated uncertainties. Training them needs a GPU; once trained, they run on a CPU in seconds.

<p align="center"><img src="docs/images/gui_explore.png" width="760" alt="the interactive platform: model parameters, simulated STM image and its FFT with the harmonics circled"></p>

## Install

Python 3.10 or newer (e.g. from [Miniforge](https://github.com/conda-forge/miniforge) or
[Anaconda](https://www.anaconda.com/download)), on Linux, Windows or macOS. Get the code with
`git clone https://github.com/AdolfoOFumega/mylattice.git` or as a ZIP from the GitHub page ("Code" → "Download
ZIP"), then in a terminal (Windows: "Miniforge Prompt" or "Anaconda Prompt"), in the mylattice folder:

```bash
pip install ".[gui]"            # the library, the command line and the interactive platform
pip install ".[gui,ml]"         # also the fits and the neural networks (installs PyTorch)
pip install ".[all]"            # everything, including Jupyter for the tutorial notebook
```

PyTorch is large: on a computer without an NVIDIA GPU, install its CPU version first,
`pip install torch --index-url https://download.pytorch.org/whl/cpu`. With conda you can also create a complete
environment from `environment.yml` (`conda env create -f environment.yml`).

## Quick start

**Interactive platform** (in your browser; see [docs/gui.md](docs/gui.md)):

```bash
mylattice-gui
```

**Tutorial notebook**: [tutorials/mylattice_tutorial.ipynb](tutorials/mylattice_tutorial.ipynb) explains the model
and every step, from building a system to the network inference (`jupyter lab tutorials/mylattice_tutorial.ipynb`).

**Command line:**

```bash
mylattice peaks scan.sxm --channel Z                       # peaks of your image -> lattice constants, angles
mylattice init my_system.yaml --layer HOPG=graphite --layer NiBr2   # template; edit with the values from `peaks`
mylattice search my_system.yaml scan.sxm --layer HOPG      # orientation of a lattice seen only through the moire
mylattice compare my_system.yaml scan.sxm                  # every measured peak labelled: order and origin
mylattice fit my_system.yaml scan.sxm                      # refine all parameters (optional, PyTorch)
```

Or in Python:

```python
from mylattice import Layer, Heterostructure, analysis

system = Heterostructure([Layer.from_material("graphite", name="HOPG", angle=11.2, amplitude=0.4),
                          Layer.from_material("NiBr2", a=3.36, angle=6.6, amplitude=1.0),
                          Layer.stripe(26.6, angle=64.5, amplitude=0.06)],
                         order=3, beta=5.5, gamma=1.0, z=4.2)
print(system.summary())                                    # twist angles, moire periods
system.simulate(size=127.5, pixels=256).plot(path="sim.png")   # image and FFT, harmonics circled (saved)
print(system.harmonics().to_text(20))                      # Fourier peaks: order, origin, period, amplitude
analysis.compare(analysis.load("scan.sxm", channel="Z"), system, out="comparison")
```

**Start with the [notebook](tutorials/mylattice_tutorial.ipynb) or the command-line
[tutorial](tutorials/README.md)** (15 minutes, on a sample image included in the repository).

## Trained networks

The networks of the paper (NiBr₂/HOPG, SnTe/NbSe₂, TaSe₂/HOPG and the two-lattice system of Fig. 1) and its measured
STM images are on Zenodo: [10.5281/zenodo.25234341](https://doi.org/10.5281/zenodo.25234341). Unpack
`mylattice_paper_networks.zip` into `Documents/mylattice/networks` (found automatically), or anywhere and add the
folder in the GUI (3 · Inference → Network), or set the environment variable `MYLATTICE_NETWORKS` to it.

New networks, for your system and field of view, can be trained from the GUI on a computer cluster
([docs/gui.md](docs/gui.md#training-on-a-cluster)) or with `mylattice-ml` ([docs/ml_inference.md](docs/ml_inference.md)).

## Documentation

| | |
|---|---|
| [Interactive platform](docs/gui.md) | `mylattice-gui`: system, exploration, inference, training on a cluster |
| [Tutorial notebook](tutorials/mylattice_tutorial.ipynb) | the model and the workflow, step by step, with figures |
| [Tutorial](tutorials/README.md) | from an STM image to the identified peaks with the command line (also as a Python script) |
| [Command line](docs/cli.md) | all commands and their outputs |
| [System file](docs/system_file.md) | how to describe a heterostructure (lattices, superstructures, model parameters) |
| [Image formats](docs/image_formats.md) | Nanonis, Createc, text matrices, screenshots; sizes and channels |
| [The model](docs/model.md) | equations, meaning of β, γ and z, conventions, what can be determined |
| [Python interface](docs/python_api.md) | `Layer`, `Heterostructure`, `Simulation`, `analysis`, `fitting`, plotting |
| [Neural networks](docs/ml_inference.md) | the inference of the paper (network + refinement): configuration, training, inference, uncertainties |
| [FAQ](docs/faq.md) | common problems |
| [Low-level interface](docs/low_level_api.md) | `Lattice2D`, `MultiLattice`, `get_density` (original interface) |

## Calculations of the paper

[examples/paper/](examples/paper/) reproduces the calculations of the manuscript:
- Fig. 1 (two twisted triangular lattices);
- the experimental systems NiBr₂/HOPG, SnTe/NbSe₂ and TaSe₂/HOPG, from the inferred parameters;
- the Supplementary figures (Bragg peaks, vacuum decay, STM artifacts);
- the neural-network workflow.

## Tests

```bash
pip install ".[all,dev]"
python -m pytest -q tests              # tests needing PyTorch or Panel are skipped when they are not installed
```

## Citation

If you use mylattice, please cite the paper *Machine-learning inference of high-order moiré modulations in van der
Waals heterostructures* (its reference will be added here when it is available) and the version of the software that
you used. Version 0.4.0: [10.5281/zenodo.25234175](https://doi.org/10.5281/zenodo.25234175); all versions:
[10.5281/zenodo.25234174](https://doi.org/10.5281/zenodo.25234174).

## License

MIT, see [LICENSE](LICENSE).
