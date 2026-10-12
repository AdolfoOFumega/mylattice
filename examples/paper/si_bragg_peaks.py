"""
Supplementary Section S2: the self harmonics of a single lattice are the Bragg peaks of the higher Brillouin zones.

A single triangular lattice (lattice I of Fig. 1, a = 6 A, A = 1) with the weights of Eq. (7), beta^(n-1)/n! with
beta = 0.7, truncated at orders N = 1..4 (no vacuum decay). Every new order adds a complete hexagonal ring of
Bragg peaks to the Fourier transform, while the real-space maxima only become sharper. The same for a stripe of
period 20 A: the m-th harmonic m q0 first appears at order m.

Run:      python si_bragg_peaks.py               (a few seconds, no GPU, no PyTorch)
Output:   output/si_bragg/bragg_peaks.png        real space and FFT for N = 1..4, peak amplitudes, stripe profiles
          output/si_bragg/bragg_peaks_N4.csv     Bragg peaks of the fourth-order model with their order
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mylattice import Heterostructure, Layer
from mylattice.plotting import ORDER_COLORS, LAYER_COLORS, mark_harmonics, show_fft, show_image

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "si_bragg"))
args = parser.parse_args()
os.makedirs(args.out, exist_ok=True)

A_LAT, BETA = 6.0, 0.7
g1 = 4 * np.pi / (np.sqrt(3) * A_LAT)               # first-shell |G| of the triangular lattice (1.209 1/A)
lattice = Heterostructure([Layer("I", "triangular", a=A_LAT, amplitude=1.0)], beta=BETA, z=0.0, name="single lattice")
color = {1: LAYER_COLORS[0], **ORDER_COLORS}

fig = plt.figure(figsize=(11, 8.2))
gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 0.9])
for i, N in enumerate((1, 2, 3, 4)):
    sim = lattice.copy(order=N).simulate(size=48.0, pixels=480)
    ax = fig.add_subplot(gs[0, i])
    show_image(ax, sim.image, sim.extent)
    ax.set_title(f"order N = {N}", fontsize=10)
    ax = fig.add_subplot(gs[1, i])
    log_power, kx, ky = sim.fft(pad=4)
    show_fft(ax, log_power, kx, ky, 5.45, dynamic_range=18.0)
    mark_harmonics(ax, sim.harmonics(min_amplitude=1e-6), ["I"], 5.45, min_amplitude=1e-6, size=28, lw=1.0)

# Bragg peak amplitudes of the N = 4 model versus |G| / g1, coloured by the lowest order that produces them
table = lattice.copy(order=4).harmonics(min_amplitude=1e-6)
table.to_csv(os.path.join(args.out, "bragg_peaks_N4.csv"))
ax = fig.add_subplot(gs[2, 0:2])
for row in table:
    ax.vlines(row["q"] / g1, 1e-5, row["amplitude"], color=color[row["order"]], lw=1.5)
    ax.scatter(row["q"] / g1, row["amplitude"], s=16, color=color[row["order"]], zorder=3)
for n in (1, 2, 3, 4):
    ax.scatter([], [], color=color[n], label=f"order {n}")
ax.set_yscale("log")
ax.set_ylim(5e-4, 2)
ax.set_xlabel("|G| / g$_1$")
ax.set_ylabel("relative peak amplitude")
ax.set_title("Bragg peaks of the N = 4 model (shells √3, 2, √7, 3, 2√3, √13, 4)", fontsize=10)
ax.legend(fontsize=8)

# stripe of period 20 A: profiles across the stripe for N = 1..4
stripe = Heterostructure([Layer.stripe(20.0, amplitude=1.0)], beta=BETA, z=0.0)
ax = fig.add_subplot(gs[2, 2:4])
x = np.linspace(-30, 30, 601)
for N in (1, 2, 3, 4):
    spectrum = stripe.copy(order=N).spectrum()
    profile = spectrum.evaluate(x, np.array([0.0]))[0]
    profile = (profile - profile.min()) / (profile.max() - profile.min())
    ax.plot(x, profile + 1.1 * (N - 1), color=color[N], label=f"N = {N}")
ax.set_xlabel("x (Å)")
ax.set_yticks([])
ax.set_title("stripe (period 20 Å): the m-th harmonic m q$_0$ appears at order m", fontsize=10)
ax.legend(fontsize=8, loc="upper right")
fig.tight_layout()
fig.savefig(os.path.join(args.out, "bragg_peaks.png"), dpi=150)
print(table.to_text(12))
print(f"figure and table in {args.out}")
