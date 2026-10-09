"""Vacuum (tip-sample) decay of the moire harmonics of NiBr2 on HOPG.

Uses the parameters of the paper figure (Figure_NiBr2_HOPG/calculations/main.py,
without the Gaussian smearing) and scans the effective tip-sample distance z.
Saves, in --outdir:

* density_fft_vs_z.png       density and log-FFT for every z
* decay_factor.png           D(q) for every z, with the stripe, moire, NiBr2 and HOPG wavevectors
* peak_amplitudes_vs_z.png   amplitude of each peak family relative to the moire peak
* peak_amplitudes_vs_z.csv   exact spectrum amplitudes and decay factors

    python examples/vacuum_decay_nibr2.py --z 0 0.5 1 2 3 5
"""
import argparse
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from mylattice import Lattice2D, MultiLattice, vacuum_decay_factor  # noqa: E402

# Parameters of the paper figure
a_hopg, a_nibr2, a_stripe = 2.456, 3.42, 27.7
phase_0, theta, theta_stripe = 6.5, 5.0, 57.0
intensity = [0.3, 1.0, 0.2]
physics = dict(order=3, self_factors=[1.0, 0.8, 0.4], cross_factors=[0.0, 5.0, 2.0])

# Peak families: (label, lattice mask, order) -- bit 0 HOPG, bit 1 NiBr2, bit 2 stripe
FAMILIES = [("stripe g1", 0b100, 1), ("moire g2", 0b011, 2), ("NiBr2 g1", 0b010, 1), ("HOPG g1", 0b001, 1)]


def build():
    HOPG = Lattice2D(lattice_type="honeycomb", a=a_hopg, alpha=phase_0 + theta)
    NiBr2 = Lattice2D(lattice_type="triangular", a=a_nibr2, alpha=phase_0)
    stripe = Lattice2D(lattice_type="stripe", a=a_stripe, alpha=phase_0 + theta_stripe)
    return MultiLattice([HOPG, NiBr2, stripe], intensity=intensity)


def family_peaks(spectrum):
    """|q| and amplitude of the shortest peak of each family."""
    table = spectrum.peak_table(min_rel_amplitude=0.0)
    out = []
    for label, mask, order in FAMILIES:
        sel = (table["lattice_mask"] == mask) & (table["order"] == order)
        i = np.flatnonzero(sel)[np.argmin(table["q_abs"][sel])]
        out.append((label, table["q_abs"][i], table["amplitude"][i]))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--z", type=float, nargs="+", default=[0.0, 0.5, 1.0, 2.0, 3.0, 5.0],
                        help="effective tip-sample distances (Angstrom)")
    parser.add_argument("--grid-size", type=int, default=200)
    parser.add_argument("--scan-area", type=float, default=140.0)
    parser.add_argument("--outdir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                         "output_vacuum_decay"))
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    ml = build()
    grid = dict(grid_size=args.grid_size, scan_area=args.scan_area)

    # Self-check: z = 0 on the exact spectrum equals the original real-space calculation
    t0 = time.perf_counter()
    legacy, x, y = ml.compute_density(vacuum_decay=False, **grid, **physics)
    t1 = time.perf_counter()
    zero, _, _ = ml.compute_density(vacuum_decay=True, z_tip=0.0, **grid, **physics)
    t2 = time.perf_counter()
    print(f"z = 0 vs real-space products: max |diff| = {np.max(np.abs(zero - legacy)):.1e} "
          f"(real space {1e3 * (t1 - t0):.0f} ms, spectrum {1e3 * (t2 - t1):.0f} ms)")

    fig, axes = plt.subplots(2, len(args.z), figsize=(3.2 * len(args.z), 6.6), squeeze=False)
    rows = []
    for j, z in enumerate(args.z):
        density, x, y, spectrum = ml.compute_density(vacuum_decay=True, z_tip=z, return_spectrum=True,
                                                     **grid, **physics)
        magnitude, kx, ky = ml.compute_fft(density, x, use_window=True, window="circular")
        axes[0, j].imshow(density, origin="lower", extent=[x[0], x[-1], y[0], y[-1]], cmap="Blues_r")
        axes[0, j].set_title(f"z = {z:g} Ang")
        axes[0, j].set_xlabel("x (Ang)")
        axes[1, j].imshow(np.log1p(magnitude), origin="lower", extent=[kx[0], kx[-1], ky[0], ky[-1]],
                          cmap="inferno")
        axes[1, j].set_xlabel("kx (1/Ang)")
        for label, q_abs, amplitude in family_peaks(spectrum):
            rows.append((z, label, q_abs, amplitude, vacuum_decay_factor(q_abs, z)))
    axes[0, 0].set_ylabel("y (Ang)")
    axes[1, 0].set_ylabel("ky (1/Ang)")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "density_fft_vs_z.png"), dpi=150)
    plt.close(fig)

    # Decay factor D(q) and the wavevectors of the peak families
    q = np.linspace(0.0, 4.5, 400)
    fig, ax = plt.subplots(figsize=(6, 4))
    for z in args.z:
        ax.plot(q, vacuum_decay_factor(q, z), label=f"z = {z:g} Ang")
    for label, q_abs, _ in family_peaks(ml.compute_spectrum(vacuum_decay=False, **physics)):
        ax.axvline(q_abs, color="gray", ls="--", lw=0.8)
        ax.text(q_abs, 1.02, label, rotation=90, va="bottom", ha="center", fontsize=8)
    ax.set_xlabel("|q| (1/Ang)")
    ax.set_ylabel("D(q) = exp(-z (sqrt(4k^2+q^2) - 2k))")
    ax.set_ylim(0, 1.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "decay_factor.png"), dpi=150)
    plt.close(fig)

    # Peak amplitudes relative to the moire peak
    with open(os.path.join(args.outdir, "peak_amplitudes_vs_z.csv"), "w") as f:
        f.write("z_tip,family,q_abs,amplitude,decay_factor\n")
        for row in rows:
            f.write("%g,%s,%.6f,%.6e,%.6e\n" % row)
    fig, ax = plt.subplots(figsize=(6, 4))
    moire = {z: amp for z, label, _, amp, _ in rows if label == "moire g2"}
    for label, _, _ in FAMILIES:
        zs = [z for z, lab, _, _, _ in rows if lab == label]
        rel = [amp / moire[z] for z, lab, _, amp, _ in rows if lab == label]
        ax.semilogy(zs, rel, "o-", label=label)
    ax.set_xlabel("z (Ang)")
    ax.set_ylabel("peak amplitude / moire amplitude")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "peak_amplitudes_vs_z.png"), dpi=150)
    plt.close(fig)
    print(f"figures written to {args.outdir}")


if __name__ == "__main__":
    main()
