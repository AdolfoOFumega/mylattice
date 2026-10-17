# Command line

After `pip install .` the command `mylattice` is available (equivalently: `python -m mylattice`). Every command
prints its options with `--help`.

| command | what it does | needs PyTorch |
|---|---|---|
| `mylattice materials` | list the materials of the database (polytype 1H/1T/1T′, lattice type, nominal lattice constant, CDW) | no |
| `mylattice init FILE --layer HOPG=graphite --layer NiBr2` | write a commented system file with these materials (`NAME=MATERIAL` names a layer) | no |
| `mylattice simulate SYSTEM` | simulated image, FFT with the harmonics circled, table of harmonics | no |
| `mylattice harmonics SYSTEM` | print the Fourier peaks of the model (order, origin, period, angle, amplitude) | no |
| `mylattice peaks IMAGE` | peaks of a measured FFT, read as lattice constants and angles | no |
| `mylattice search SYSTEM IMAGE --layer L` | orientation (and lattice constant) of one layer that best explains the measured peaks | no |
| `mylattice compare SYSTEM IMAGE` | label every measured peak with the harmonic of the model that produces it | no |
| `mylattice fit SYSTEM IMAGE` | refine all parameters against the image (gradient fit on the CPU) | yes |
| `mylattice-ml ...` | neural-network inference (train, infer = network + refinement, benchmark and calibration): [ml_inference.md](ml_inference.md) | yes |

## Options for measured images

`peaks`, `search`, `compare` and `fit` take the same image options:

| option | meaning |
|---|---|
| `--size W` | width of the image in Å (for `.npy`, text matrices without header, screenshots; overrides raw files) |
| `--channel C` | channel of a raw file: index, or Nanonis name (`Z`, `"Z backward"`, `"LI Demod 1 X"`) |
| `--scale-bar L` | length (Å) of a scale bar burned into a screenshot |
| `--colormap NAME` | colour map of a screenshot (default: any map monotonic in brightness) |
| `--origin upper/lower` | first row of the file at the top (default) or at the bottom of the scan |

Options of every command: `--help` (with the defaults), `--debug` before the command name
(`mylattice --debug compare ...`) to see the full Python traceback of an error, and `--show` (simulate,
compare) to open the figure in a window.

## Outputs

`simulate`, `peaks`, `compare` and `fit` write into a folder named after their input (change it with `--out`);
`materials`, `harmonics` and `search` only print (`harmonics --csv` writes the table):

| command | folder | files |
|---|---|---|
| `simulate` | `<system>_simulation/` | `simulation.png`, `simulation_image.txt` (opens in Gwyddion), `simulation_image.npy`, `simulation_harmonics.csv`, `simulation_system.yaml` |
| `peaks` | `<image>_peaks/` | `peaks.png` (numbered peaks), `measured_peaks.csv` |
| `compare` | `<image>_comparison/` | `comparison.png`, `assignment.csv` (each measured peak with its order, kind and origin), `measured_peaks.csv`, and the simulation files |
| `fit` | `<image>_fit/` | `fitted_system.yaml`, `comparison.png`, `assignment.csv`, `fit.json` and `report.json` (metrics, correlations, Laplace uncertainties, which are lower bounds), `refine.log`, `refine_config.yaml`, `reconstruct_main.py` |

## Typical session

```bash
mylattice peaks scan.sxm --channel Z                    # what is in the image?
mylattice init my_system.yaml --layer HOPG=graphite --layer NiBr2
# edit my_system.yaml with the lattice constants and angles from `peaks`
mylattice search my_system.yaml scan.sxm --layer HOPG   # a lattice seen only through the moire
mylattice compare my_system.yaml scan.sxm               # which peaks are moire / high order?
mylattice fit my_system.yaml scan.sxm                   # refine everything (optional)
```

See the [tutorial](../tutorials/README.md) for a complete example with the sample image.
