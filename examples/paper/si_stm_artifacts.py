"""
Supplementary Section S3: the STM artifacts added to the synthetic training images of the neural networks.

A single triangular lattice (a = 6 A, orders 1-3, beta = 0.7, z = 1 A; 10 x 10 nm^2, 256 px, as the training
images of the Fig. 1 network) with one artifact at a time, at the upper end of its training range, and all of
them together as in a training image. The artifact model is mylattice.ml.artifacts.ArtifactModel; the ranges of
the paper network are in ml/fig1_bilayer.yaml (section `artifacts`).

Requires: PyTorch (pip install "mylattice[ml]").
Run:      python si_stm_artifacts.py             (about 10 s on a CPU)
Output:   output/si_artifacts/artifacts_real.png and artifacts_fft.png
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from mylattice import Heterostructure, Layer
from mylattice.analysis import fourier_power
from mylattice.ml.artifacts import ArtifactModel
from mylattice.ml.torch_spectral import Grid
from mylattice.plotting import show_fft, show_image

HERE = os.path.dirname(os.path.abspath(__file__))
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--out", default=os.path.join(HERE, "output", "si_artifacts"))
args = parser.parse_args()
os.makedirs(args.out, exist_ok=True)

N_PX, SIZE = 256, 100.0
lattice = Heterostructure([Layer("I", "triangular", a=6.0)], order=3, beta=0.7, z=1.0)
grid = Grid(N_PX, SIZE / N_PX)


def standardized(system):
    img = system.simulate(size=SIZE, pixels=N_PX).image
    return (img - img.mean()) / img.std()


clean = standardized(lattice)
# one artifact at a time (ranges collapsed to a single value, probability 1); * = exaggerated for visibility
PANELS = [
    ("clean", None),
    ("white noise", {"white_noise": {"std": [0.5, 0.5]}}),
    ("1/f noise", {"pink_noise": {"std": [0.4, 0.4], "exponent": [2.0, 2.0]}}),
    ("quantization*", {"quantize": {"levels": 5, "clip_frac": [0.01, 0.01]}}),
    ("scan-line offsets", {"line_offsets": {"std": [0.4, 0.4], "ar": [0.9, 0.9]}}),
    ("scan-line gain*", {"line_gain": {"std": [0.25, 0.25], "ar": [0.9, 0.9]}}),
    ("scan-line jitter", {"line_jitter": {"std_px": [0.6, 0.6], "ar": [0.6, 0.6]}}),
    ("line glitches", {"line_glitches": {"count": [15, 15], "length_px": [5, 150], "amp": [2.0, 6.0]}}),
    ("adsorbates", {"adsorbates": {"count": [5, 5], "radius": [3.0, 6.0], "height": [2.0, 6.0], "smear": [1.0, 3.0]}}),
    ("vacancies", {"vacancies": {"count": [8, 8], "radius": [1.5, 2.5], "depth": [1.0, 2.0]}}),
    ("inhomogeneity", {"inhomogeneity": {"amp": [0.25, 0.25]}}),
    ("tip change*", {"tip_change": {"gain": [0.5, 0.5], "extra_blur": [1.0, 1.0]}}),
    ("plane and bow", {"plane": {"slope": [3.0, 3.0], "bow": [1.0, 1.0]}}),
    ("scan drift", "drift"),
    ("rendering blur*", {"render_blur": {"sigma_px": [1.2, 1.2]}}),
    ("all (training draw)", "all"),
]
training = yaml.safe_load(open(os.path.join(HERE, "ml", "fig1_bilayer.yaml")))["artifacts"]
images = []
for i, (title, spec) in enumerate(PANELS):
    gen = torch.Generator().manual_seed(100 + i)
    if spec is None:
        img = clean
    elif spec == "drift":
        img = standardized(lattice.copy(drift=(0.035, 0.019)))      # exact affine distortion of the synthesis
    elif spec == "all":
        base = standardized(lattice.copy(drift=(0.02, -0.015)))
        model = ArtifactModel({k: v for k, v in training.items() if k not in ("drift", "strength_ramp")}, grid, "x")
        img = model.apply(torch.tensor(base[None], dtype=torch.float32), gen, strength=1.0)[0][0].double().numpy()
    else:
        name = next(iter(spec))
        model = ArtifactModel({name: dict(spec[name], prob=1.0)}, grid, "x")
        img = model.apply(torch.tensor(clean[None], dtype=torch.float32), gen)[0][0].double().numpy()
    images.append((title, img))

extent = (-SIZE / 2, SIZE / 2, -SIZE / 2, SIZE / 2)
for kind in ("real", "fft"):
    fig, axs = plt.subplots(4, 4, figsize=(10, 10.6))
    for ax, (title, img) in zip(axs.ravel(), images):
        if kind == "real":
            show_image(ax, img, extent, scale_bar=title == "clean")
        else:
            log_power, kx, ky = fourier_power(img, SIZE / N_PX)
            show_fft(ax, log_power, kx, ky, 4.1)
        ax.set_title(title, fontsize=9)
    fig.suptitle("STM artifacts of the training images" + (" (Fourier power)" if kind == "fft" else "")
                 + "; * exaggerated beyond the training range for visibility", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, f"artifacts_{kind}.png"), dpi=130)
print(f"figures in {args.out}")
