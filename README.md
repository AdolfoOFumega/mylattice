# mylattice

**Identify moiré and high-order modulations in STM images of van der Waals heterostructures.**

When several periodicities coexist in a heterostructure, the Fourier transform (FFT) of an STM image contains
many more peaks than the lattices themselves:
- moiré peaks between the lattices;
- harmonics of each lattice;
- satellites that mix all of them.

mylattice models the image as nonlinear combinations of the plane waves of the primary lattices (atomic
lattices, charge density waves, stripe orders). It tells you which combination produces each peak, and fits
the model to your measurement. It accompanies the paper *High-order moiré modulations in van der Waals
heterostructures*.

- **For experimentalists:** a few commands, no programming needed. Load your raw image (Nanonis, Createc,
  Gwyddion export or even a screenshot), describe your heterostructure in a short text file, and get every FFT
  peak labelled with its order and origin.
- **Physics:** the model of the paper, with the exact Fourier spectrum of every order and the vacuum
  (tip–sample) decay of every harmonic.
- **Automatic inference:** a gradient fit on a normal computer, or the neural networks of the paper, which also
  give calibrated uncertainties. Training them needs a GPU; once trained (the networks of the paper will be
  published), they run on a CPU in seconds.

<p align="center"><img src="docs/images/comparison_example.jpg" width="560" alt="measured image and its FFT with the harmonics of the model circled; simulation of the model"></p>

## Install

Python 3.8 or newer (e.g. from [Anaconda](https://www.anaconda.com/download)). Get the code with
`git clone https://github.com/AdolfoOFumega/mylattice.git` or as a ZIP from the GitHub page ("Code" → "Download
ZIP"), then in a terminal (Windows: "Anaconda Prompt"), in the mylattice folder:

```bash
pip install .            # everything except the fits and the neural networks
pip install ".[ml]"      # also `mylattice fit` and `mylattice-ml` (installs PyTorch)
```

## Quick start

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

**Start with the [tutorial](tutorials/README.md).** It takes 15 minutes, runs on a sample image included in
the repository, and needs no programming.

## Documentation

| | |
|---|---|
| [Tutorial](tutorials/README.md) | from an STM image to the identified peaks, step by step (also as a Python script) |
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
pip install ".[dev]"
python -m pytest -q tests              # tests needing PyTorch are skipped when it is not installed
```

## Citation

If you use mylattice, please cite the paper (see [CITATION.cff](CITATION.cff)).

## License

MIT, see [LICENSE](LICENSE).
