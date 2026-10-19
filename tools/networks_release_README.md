# Trained networks of the paper "Machine-learning inference of high-order moiré modulations in van der Waals heterostructures"

Networks of the machine-learning inference of mylattice (`mylattice.ml`): neural-network inference plus refinement.
Unpack this folder into `Documents/mylattice/networks` (found automatically), or anywhere and add it in the GUI
(3 · Inference -> Network) or set `MYLATTICE_NETWORKS` to it; or unpack it into `examples/paper/ml/` of the repository. Each configuration finds its network in `runs/<name>/`, next to
`refine_calibration.json` (calibrated uncertainties of the refinement). The step-2 networks are the optional second
networks trained for the images of the paper.

| name | step | system | used for |
|---|---|---|---|
| `fig1_bilayer` | 1 | any two triangular lattices (a_I 5.6–7.5 Å, a_II 4.0–5.4 Å), 10 × 10 nm², 256 px | tests of the ML section (Fig. 2) |
| `fig1_bilayer_step2` | 2 | the worked example of Fig. 2 | |
| `nibr2_hopg` | 1 | NiBr₂ + HOPG + stripe, 12.75 nm, 256 px | Fig. 3 |
| `nibr2_hopg_step2` | 2 | the NiBr₂/HOPG image of Fig. 3 | |
| `snte_nbse2` | 1 | SnTe + NbSe₂ + 3×1 CDW stripe, 25 nm, 256 px | Fig. 4 |
| `snte_nbse2_step2` | 2 | the SnTe/NbSe₂ image of Fig. 4 | |
| `tase2_hopg` | 1 | TaSe₂ CDW (reference) + TaSe₂ + HOPG tied, 10.44 nm, 256 px | Fig. 5 |
| `tase2_hopg_step2` | 2 | the TaSe₂/HOPG map of Fig. 5 | |

**Running them.** They run on a CPU: about 20 s per image for the network estimate, 1-2 minutes with the
refinement (the protocol of the paper):

```bash
cd examples/paper
mylattice-ml infer ml/nibr2_hopg.yaml --image data/measurements/nibr2_hopg_synthetic.txt --out result
mylattice-ml infer ml/nibr2_hopg.yaml --image data/measurements/nibr2_hopg_synthetic.txt --no-refine --out network_only
```

or with buttons: `mylattice-gui` (Inference -> Data, Network, Results).

**Image geometry.**
- **Step-1 networks** work for any image of their system with the field of view and pixels of their
  configuration (`image` section). Larger images are resampled onto that grid.
- **Step-2 networks** belong to the image of the paper. The synthetic stand-ins in
  `examples/paper/data/measurements/` share its geometry.

**SnTe.** The step-2 network `snte_nbse2_step2` was trained with the geometry of the step-1 network of an earlier
model (independent weights per order). The exponential-law step-1 network `snte_nbse2` finds a twin solution of
the weak NbSe₂ lattice on the paper image (moiré twins, Supplementary Section S4).

`manifest.json` lists the SHA-256 checksum, size, training steps and validation metrics of every network. Every
`best.pt` contains the weights (exponential moving average), the training configuration, its fingerprint and the
calibration of the uncertainties.
