"""
Figures in the style of the paper: real-space maps in a blue colormap, Fourier power in inverted grey (peaks
black on white), harmonics circled with one colour per primary lattice (first order) and per order (>= 2), black
scale bars and frames.
"""
import numpy as np

# first-order peaks: one colour per layer (as lattice I red, II blue in Fig. 1 of the paper)
LAYER_COLORS = ["#e8202a", "#2a7fe8", "#16b6d6", "#ff8c1a", "#6f6f6f", "#9467bd", "#8c564b"]
# higher orders: g2 green, g3 yellow (Fig. 1), then purple, brown, ...
ORDER_COLORS = {2: "#21b021", 3: "#e8b400", 4: "#b040c0", 5: "#8c564b", 6: "#e377c2", 7: "#7f7f7f"}


def _plt():
    import matplotlib.pyplot as plt
    return plt


def nice_length(width):
    """A round scale-bar length (1, 2 or 5 x 10^k) close to a fifth of the width."""
    target = width / 5.0
    exp = np.floor(np.log10(target))
    for m in (5, 2, 1):
        if m * 10 ** exp <= target:
            return m * 10 ** exp
    return 10 ** exp


def show_image(ax, data, extent, cmap="Blues_r", scale_bar=True, percentiles=(0.5, 99.5)):
    """Framed map without axes (row 0 of data at the bottom), with a black scale bar."""
    lo, hi = np.percentile(data, percentiles)
    ax.imshow(data, origin="lower", extent=extent, cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(1.6)
    if scale_bar:
        width = extent[1] - extent[0]
        length = nice_length(width)
        label = f"{length / 10:g} nm" if length >= 10 else f"{length:g} Å"
        x1 = extent[1] - 0.06 * width
        y = extent[2] + 0.07 * (extent[3] - extent[2])
        ax.plot([x1 - length, x1], [y, y], color="black", lw=3, solid_capstyle="butt")
        ax.text(x1 - length / 2, y + 0.035 * (extent[3] - extent[2]), label, color="black", ha="center",
                va="bottom", fontsize=9)


def show_fft(ax, log_power, kx, ky, kmax, contrast=(55, 99.95), dynamic_range=12.0):
    """
    Fourier power (log scale, inverted grey) in |kx|, |ky| <= kmax, framed, with a k-range label.

    The grey scale spans the percentiles `contrast` of the shown region, limited to `dynamic_range` e-folds below
    the strongest peak (hides the ringing of the window around very strong peaks of clean simulations).
    """
    sx, sy = np.abs(kx) <= kmax, np.abs(ky) <= kmax
    crop = log_power[np.ix_(sy, sx)]
    lo, hi = np.percentile(crop, contrast)
    lo = max(lo, crop.max() - dynamic_range)
    ax.imshow(crop, origin="lower", extent=(kx[sx][0], kx[sx][-1], ky[sy][0], ky[sy][-1]), cmap="gray_r",
              vmin=lo, vmax=hi, interpolation="nearest")
    ax.set_xlim(-kmax, kmax)
    ax.set_ylim(-kmax, kmax)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(1.6)
    ax.set_xlabel(f"|k$_x$|, |k$_y$| ≤ {kmax:.2f} Å$^{{-1}}$", fontsize=7, color="0.3", labelpad=2)


def harmonic_color(row, layer_names):
    if row["order"] == 1 and len(row["layers"]) == 1:
        return LAYER_COLORS[layer_names.index(row["layers"][0]) % len(LAYER_COLORS)]
    return ORDER_COLORS.get(row["order"], "#7f7f7f")


def harmonic_label(row):
    if row["order"] == 1 and len(row["layers"]) == 1:
        return f"g$_1$ {row['layers'][0]}"
    return f"g$_{row['order']}$"


def mark_harmonics(ax, table, layer_names, kmax, min_amplitude=0.01, max_order=None, size=60, lw=1.3, legend=True):
    """Open circles at +-q of every harmonic of a HarmonicTable, coloured by layer (first order) or order."""
    seen = {}
    rows = [r for r in table if r["amplitude"] >= min_amplitude and (max_order is None or r["order"] <= max_order)]
    for r in sorted(rows, key=lambda r: -r["order"]):            # lowest order drawn on top
        color = harmonic_color(r, layer_names)
        for s in (1, -1):
            x, y = s * r["kx"], s * r["ky"]
            if abs(x) <= 0.97 * kmax and abs(y) <= 0.97 * kmax:
                ax.scatter(x, y, s=size, facecolors="none", edgecolors=color, linewidths=lw, zorder=3 + 0.1 * (9 - r["order"]))
                seen[harmonic_label(r)] = (r["order"], color)
    if legend and seen:
        for label, (order, color) in sorted(seen.items(), key=lambda kv: (kv[1][0], kv[0])):
            ax.scatter([], [], s=40, facecolors="none", edgecolors=color, linewidths=lw, label=label)
        # outside the panel (right), so that it never hides peaks
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7, frameon=False, handletextpad=0.2,
                  borderpad=0.2, labelspacing=0.3, borderaxespad=0.0)
    return seen


def plot_simulation(sim, kmax=None, min_amplitude=0.01, max_order=None, title=None, path=None):
    """Image and Fourier power of a Simulation, with the harmonics circled."""
    plt = _plt()
    from .analysis import default_kmax
    names = [l.name for l in sim.system.layers]
    kmax = kmax or default_kmax(sim)
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 4.4))
    show_image(axs[0], sim.image, sim.extent)
    axs[0].set_title("simulated image", fontsize=10, loc="left")
    logp, kx, ky = sim.fft()
    show_fft(axs[1], logp, kx, ky, kmax)
    mark_harmonics(axs[1], sim.harmonics(min_amplitude=min_amplitude), names, kmax, min_amplitude, max_order)
    axs[1].set_title("Fourier power and harmonics of the model", fontsize=10, loc="left")
    if title or sim.system.name:
        fig.suptitle(title or sim.system.name, fontsize=11)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def plot_comparison(image, sim, assignments=None, kmax=None, min_amplitude=0.01, max_order=None, title=None,
                    path=None):
    """
    2 x 2 figure: measured image and its Fourier power with the harmonics of the model circled (top), simulation
    of the model on the same field of view and its Fourier power (bottom). Measured peaks that no harmonic
    explains are marked with red crosses.
    """
    from .analysis import fourier_power, level
    plt = _plt()
    names = [l.name for l in sim.system.layers]
    data = level(image.data)
    ny, nx = data.shape
    extent = (0, nx * image.dx, 0, ny * image.dx)
    from .analysis import default_kmax
    kmax = kmax or default_kmax(sim, image.dx)
    harmonics = sim.harmonics(min_amplitude=min_amplitude)
    fig, axs = plt.subplots(2, 2, figsize=(9.4, 8.8))
    show_image(axs[0, 0], data, extent)
    axs[0, 0].set_title("measurement", fontsize=10, loc="left")
    logp, kx, ky = fourier_power(data, image.dx)
    show_fft(axs[0, 1], logp, kx, ky, kmax)
    mark_harmonics(axs[0, 1], harmonics, names, kmax, min_amplitude, max_order)
    if assignments:
        bad = [a for a in assignments if a["label"] == "unassigned"]
        for a in bad:
            for s in (1, -1):
                axs[0, 1].scatter(s * a["kx"], s * a["ky"], marker="x", s=30, color="red", lw=1.0, zorder=6)
        n_ok = len(assignments) - len(bad)
        axs[0, 1].set_title(f"its Fourier power: {n_ok} of {len(assignments)} peaks explained", fontsize=10,
                            loc="left")
    else:
        axs[0, 1].set_title("its Fourier power and the harmonics of the model", fontsize=10, loc="left")
    show_image(axs[1, 0], sim.image, sim.extent)
    axs[1, 0].set_title("model (same field of view)", fontsize=10, loc="left")
    logp, kx, ky = sim.fft()
    show_fft(axs[1, 1], logp, kx, ky, kmax)
    mark_harmonics(axs[1, 1], harmonics, names, kmax, min_amplitude, max_order, legend=False)
    axs[1, 1].set_title("Fourier power of the model", fontsize=10, loc="left")
    if title or sim.system.name:
        fig.suptitle(title or sim.system.name, fontsize=11)
    fig.tight_layout()
    if path:
        import os
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig
