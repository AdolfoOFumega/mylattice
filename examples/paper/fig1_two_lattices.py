"""
Figure 1 of the paper: two twisted triangular lattices and the emergence of moire and higher-order peaks.

Two triangular lattices, a_I = 6 A and a_II = 5 A, rotated by 15 deg, with amplitudes A_I = 1 and A_II = 0.62,
nonlinearity beta = 0.32 and coupling gamma = 1 (paper, Eq. 7), no vacuum decay. The density is truncated at the
first, second and third order: the real-space image barely changes, but its Fourier transform shows the moire
(second order) and satellite (third order) peaks appearing.

Run:      python fig1_two_lattices.py            (a few seconds, no GPU, no PyTorch)
Output:   output/fig1/fig1.png                   real space (top) and FFT (bottom) for orders 1, 2, 3
          output/fig1/harmonics_order3.csv       every Fourier peak of the third-order model
          output/fig1/system.yaml                the parameters as a system file (try: mylattice simulate system.yaml)
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mylattice import Heterostructure, Layer
from mylattice.plotting import mark_harmonics, show_fft, show_image

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "fig1"))
args = parser.parse_args()
os.makedirs(args.out, exist_ok=True)

# --- the heterostructure of Fig. 1(a) -------------------------------------------------------------------------
lattice_I = Layer("I", "triangular", a=6.0, angle=0.0, amplitude=1.0)
lattice_II = Layer("II", "triangular", a=5.0, angle=15.0, amplitude=0.62)
system = Heterostructure([lattice_I, lattice_II], order=3, beta=0.32, gamma=1.0, z=0.0, name="Fig. 1")
print(system.summary())
system.save(os.path.join(args.out, "system.yaml"))

# --- densities truncated at orders 1, 2, 3 (Fig. 1c-h) ---------------------------------------------------------
K_RANGE = 2.2                                     # 1/A, as in the paper figure
fig, axs = plt.subplots(2, 3, figsize=(10, 6.8))
for col, order in enumerate((1, 2, 3)):
    model = system.copy(order=order)
    # real space: 10 x 10 nm^2 as in the paper
    sim = model.simulate(size=100.0, pixels=512)
    show_image(axs[0, col], sim.image, sim.extent)
    axs[0, col].set_title(["First", "Second", "Third"][col] + " order", fontsize=10)
    # Fourier transform of a larger field of view (sharper peaks)
    big = model.simulate(size=400.0, pixels=1024)
    log_power, kx, ky = big.fft()
    show_fft(axs[1, col], log_power, kx, ky, K_RANGE)
    mark_harmonics(axs[1, col], big.harmonics(min_amplitude=0.01), ["I", "II"], K_RANGE, min_amplitude=0.01)
fig.suptitle("Two triangular lattices (6 Å and 5 Å, 15°): moiré and higher-order peaks appear with the order")
fig.tight_layout()
fig.savefig(os.path.join(args.out, "fig1.png"), dpi=150)

# --- the Fourier peaks of the third-order model ----------------------------------------------------------------
table = system.harmonics(min_amplitude=1e-3)
table.to_csv(os.path.join(args.out, "harmonics_order3.csv"))
print("\nStrongest Fourier peaks of the third-order model (I(n1,n2) = n1 b1 + n2 b2 of lattice I):")
print(table.to_text(15))
moire = max(table.filter(kind="cross", order=2), key=lambda row: row["period"])
print(f"\nlongest moire period (second-order cross peak {moire['label']}): {moire['period']:.2f} A")
print(f"figure and tables in {args.out}")
