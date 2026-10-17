"""
Supplementary Section S2: vacuum (tip-sample) decay of the Fourier components.

In the Tersoff-Hamann picture a Fourier component q of the surface density reaches the tip attenuated by
D(q) = exp[-z (sqrt(4 kappa^2 + q^2) - 2 kappa)], kappa = 0.512 sqrt(phi) 1/A (phi: work function). mylattice
applies D at the true wavevector of every harmonic. Here the single triangular lattice of Section S1 (a = 6 A,
orders 1-4, beta = 0.7) is shown for tip-sample distances z = 0, 1, 2 and 4 A: the high-order Bragg peaks fade from
the outside in and the real-space maxima broaden. The ratio of every Bragg shell to the first one decays
exponentially with z, faster for larger |G|.

Run:      python si_vacuum_decay.py              (a few seconds, no GPU, no PyTorch)
Output:   output/si_decay/vacuum_decay.png
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mylattice import Heterostructure, Layer, vacuum_decay_factor
from mylattice.plotting import ORDER_COLORS, LAYER_COLORS, mark_harmonics, show_fft, show_image

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "si_decay"))
args = parser.parse_args()
os.makedirs(args.out, exist_ok=True)

A_LAT, BETA = 6.0, 0.7
g1 = 4 * np.pi / (np.sqrt(3) * A_LAT)
lattice = Heterostructure([Layer("I", "triangular", a=A_LAT)], order=4, beta=BETA, name="single lattice")
color = {1: LAYER_COLORS[0], **ORDER_COLORS}

fig = plt.figure(figsize=(11, 8.2))
gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 0.9])
for i, z in enumerate((0.0, 1.0, 2.0, 4.0)):
    sim = lattice.copy(z=z).simulate(size=48.0, pixels=480)
    ax = fig.add_subplot(gs[0, i])
    show_image(ax, sim.image, sim.extent)
    ax.set_title(f"z = {z:g} Å", fontsize=10)
    ax = fig.add_subplot(gs[1, i])
    log_power, kx, ky = sim.fft(pad=4)
    show_fft(ax, log_power, kx, ky, 5.45, dynamic_range=18.0)
    mark_harmonics(ax, sim.harmonics(min_amplitude=1e-6), ["I"], 5.45, min_amplitude=1e-6, size=28, lw=1.0)

# D(q) for several z (phi = 4.5 eV), with the Bragg shells marked
q = np.linspace(0, 5.3, 400)
ax = fig.add_subplot(gs[2, 0:2])
for shell, order in ((1, 1), (np.sqrt(3), 2), (2, 2), (np.sqrt(7), 3), (3, 3), (np.sqrt(12), 4), (np.sqrt(13), 4), (4, 4)):
    ax.axvline(shell * g1, color=color[order], lw=0.8, ls=":")
for z in (0.5, 1.0, 2.0, 4.0, 6.0):
    ax.semilogy(q, vacuum_decay_factor(q, z), label=f"z = {z:g} Å")
ax.set_ylim(1e-6, 1.5)
ax.set_xlabel("q (Å$^{-1}$)")
ax.set_ylabel("D(q)")
ax.set_title("vacuum decay factor (φ = 4.5 eV); dotted: Bragg shells", fontsize=10)
ax.legend(fontsize=8)

# amplitude of every Bragg shell relative to the first one, versus z
zs = np.linspace(0, 6, 31)
ratios = {}
for z in zs:
    table = lattice.copy(z=z).harmonics(min_amplitude=0.0)
    first = max(r["amplitude"] for r in table if r["order"] == 1)
    for r in table:
        key = round(r["q"] / g1, 3)
        ratios.setdefault((key, r["order"]), {})[z] = r["amplitude"] / first
ax = fig.add_subplot(gs[2, 2:4])
for (shell, order), values in sorted(ratios.items()):
    if shell > 1.01:
        ax.semilogy(list(values), list(values.values()), color=color[order], lw=1.2)
        ax.text(6.05, list(values.values())[-1], f"{shell:.2f}", fontsize=6, color=color[order], va="center")
ax.set_xlim(0, 6.7)
ax.set_xlabel("z (Å)")
ax.set_ylabel("shell / first shell")
ax.set_title("Bragg shells relative to the first one (label: |G|/g$_1$)", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(args.out, "vacuum_decay.png"), dpi=150)
print(f"kappa(4.5 eV) = {lattice.kappa:.4f} 1/A; D(g1) at z = 2 A: {vacuum_decay_factor(g1, 2.0):.3f}")
print(f"figure in {args.out}")
