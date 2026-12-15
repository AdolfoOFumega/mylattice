# Calculations of the paper

Scripts that reproduce the calculations of *Machine-learning inference of high-order moiré modulations in van der Waals heterostructures*.
Every script explains at the top what it computes, how long it takes and what it writes. Results go to
`output/<name>/`. Run them from this folder after installing mylattice (`pip install .` in the repository
folder).

| script | paper | what it shows | time | needs |
|---|---|---|---|---|
| `fig1_two_lattices.py` | Fig. 1 | two twisted triangular lattices: moiré and satellite peaks appear with the order | 3 s | – |
| `nibr2_hopg.py` | Fig. 3 | NiBr₂ on HOPG: inferred parameters, twist, moiré and stripe periods, reconstruction, every peak labelled | 2 s | – |
| `snte_nbse2.py` | Fig. 4 | SnTe on NbSe₂ with the 3×1 CDW: parameters, reconstructions with and without the CDW | 2 s | – |
| `tase2_hopg.py` | Fig. 5 | TaSe₂ on HOPG: the √3 ring as the third-order harmonic g(HOPG) − g(TaSe₂) − q(CDW), reconstruction | 2 s | – |
| `si_bragg_peaks.py` | SI S1, Fig. S1 | self harmonics of a single lattice = Bragg peaks of the higher Brillouin zones | 3 s | – |
| `si_vacuum_decay.py` | SI S2, Fig. S2 | vacuum decay of the harmonics for several tip–sample distances | 5 s | – |
| `si_stm_artifacts.py` | SI S3, Figs. S3–S4 | the STM artifacts of the training images | 10 s | PyTorch |
| `ml/fig1_worked_example.py` | Fig. 2 | synthetic measurement of the Fig. 1 system with artifacts, analysed on a CPU | 1 min | PyTorch |
| `mylattice-ml infer ml/<system>.yaml --image <scan>` | Figs. 2–5 | inference of an image: network estimate + refinement, with calibrated 68 % intervals | 1–3 min | PyTorch (CPU) |
| `ml/run_two_step.sh` | SI | optional: a second network trained for an image (step 2 of earlier versions) | ~30 min | PyTorch, GPU |

## Data

`data/` contains the results of the paper used by the scripts:

| file | content |
|---|---|
| `<system>_fit.json` | parameters inferred for the image of the paper (network + refinement): geometry, amplitudes, β, γ, z, registry, scan drift. They can also be used directly as system files (`mylattice simulate data/nibr2_hopg_fit.json`) |
| `<system>_estimates.json` | the inferred parameters with their calibrated 68 % intervals, and the agreement of each reconstruction with its measurement |
| `fig1_truth.json` | the parameters of Fig. 1, the ground truth of the ML tests |

**Images.** The measured images are not part of the repository yet. In their place, `data/measurements/`
holds **synthetic stand-ins** (see its README): images simulated from the inferred parameters, on the grid of
each measurement and with realistic STM artifacts, as text matrices like those Gwyddion exports.
- **By default** the scripts of the experimental systems identify every Fourier peak of these images
  (`output/<system>/comparison/`).
- **With `--image`** they analyse a measured image instead:

  ```bash
  python nibr2_hopg.py --image scan.png --size 127.5
  ```

- **With `--no-image`** they show the model only.

For images of your own system, follow the [tutorial](../../tutorials/README.md) with your own system file.

## Neural networks

The trained networks of the paper are on Zenodo ([10.5281/zenodo.25234341](https://doi.org/10.5281/zenodo.25234341)).
They run on a CPU, in about 20 s per image; see
[docs/ml_inference.md](../../docs/ml_inference.md#trained-networks-of-the-paper).

`ml/` holds the configurations of the networks of the paper:

| file | system |
|---|---|
| `fig1_bilayer.yaml` | the Fig. 1 system, used for the tests of the ML section |
| `nibr2_hopg.yaml` | NiBr₂ on HOPG |
| `snte_nbse2.yaml` | SnTe on NbSe₂ |
| `tase2_hopg.yaml` | TaSe₂ on HOPG |

On a CPU, the protocol of the paper (network estimate + refinement) for one image runs with:

```bash
mylattice-ml infer ml/nibr2_hopg.yaml --image scan.png --out result
```

The size of the image comes from the `experiment` section of the configuration. `nibr2_hopg.yaml` reads it from
a 5 nm scale bar burned into the image (`scale_bar`); the other configurations use `scan_size`. Adapt it to your
image.

Details: [docs/ml_inference.md](../../docs/ml_inference.md).
