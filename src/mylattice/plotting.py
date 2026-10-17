"""
Figures in the style of the paper: real-space maps in a blue colormap, Fourier power in inverted grey (peaks
black on white), harmonics circled with one colour per primary lattice (first order) and per order (>= 2), black
scale bars and frames.
"""
import numpy as np

# first-order peaks: one colour per layer (as lattice I red, II blue in Fig. 1 of the paper)
# circles of the harmonics: saturated colours only (no grey, black or white: they vanish on the grey-scale FFT)
LAYER_COLORS = ["#e8202a", "#2a7fe8", "#16b6d6", "#ff8c1a", "#d81b9a", "#9467bd", "#8c564b"]
# higher orders: g2 green, g3 yellow (Fig. 1), then purple, brown, pink, olive (and again from green)
ORDER_COLORS = {2: "#21b021", 3: "#e8b400", 4: "#b040c0", 5: "#8c564b", 6: "#e377c2", 7: "#bcbd22"}


# further saturated colours for the groups whose preferred colour is already taken (or too close to a taken one)
EXTRA_COLORS = ["#00a08a", "#8fd400", "#6a3dff", "#b33c00", "#5ec8ff", "#7a1f5c", "#3de0a0", "#003c9e", "#ff3d9a",
                "#a07800"]
MEASURED_COLOR = "#ff7f0e"     # crosses of the detected peaks (no circle group gets a colour close to it)
SHARED_COLOR = "#00a08a"       # first-order peaks shared by several lattices (e.g. a commensurate superstructure)
MIN_COLOR_DISTANCE = 30.0      # CIE Lab distance between the colours of two groups of one figure


def order_color(order):
    """Preferred colour of the circles of the harmonics of an order >= 2 (cycling beyond order 7)."""
    order = int(order)
    return ORDER_COLORS[order] if order in ORDER_COLORS else ORDER_COLORS[2 + (order - 2) % len(ORDER_COLORS)]


def _lab(color):
    """CIE Lab (D65) of a matplotlib colour: distances between Lab colours follow perceived differences."""
    from matplotlib.colors import to_rgb
    rgb = np.asarray(to_rgb(color), dtype=float)
    rgb = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    xyz = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]) @ rgb
    t = xyz / np.array([0.95047, 1.0, 1.08883])
    f = np.where(t > 0.008856, np.cbrt(t), 7.787 * t + 16.0 / 116.0)
    return np.array([116.0 * f[1] - 16.0, 500.0 * (f[0] - f[1]), 200.0 * (f[1] - f[2])])


def distinct_colors(preferred, reserved=(MEASURED_COLOR,), min_distance=MIN_COLOR_DISTANCE):
    """
    One colour per group of a figure, in order: the preferred colour if it differs clearly (CIE Lab distance >=
    min_distance) from the colours already given and from the reserved ones, otherwise the first colour of the
    palette (layers, orders, extra; then generated hues) that does. Groups never share a colour.
    """
    import colorsys
    used = [_lab(c) for c in reserved]
    pool = list(dict.fromkeys(list(LAYER_COLORS) + list(ORDER_COLORS.values()) + EXTRA_COLORS))
    generated = []
    for k in range(64):                                          # hues spaced by the golden angle
        r, g, b = colorsys.hsv_to_rgb((0.11 + 0.618034 * k) % 1.0, 0.85, 0.85 if k % 2 else 0.65)
        generated.append("#%02x%02x%02x" % (round(255 * r), round(255 * g), round(255 * b)))
    out = []
    for color in preferred:
        best, best_d = None, -1.0
        for c in [color] + pool + generated:
            d = min((float(np.linalg.norm(_lab(c) - u)) for u in used), default=np.inf)
            if d >= min_distance:
                best = c
                break
            if d > best_d:
                best, best_d = c, d
        out.append(best)
        used.append(_lab(best))
    return out


def group_of(order, layers):
    """Legend group of a harmonic: 'g1 <layer>' (first order of one lattice), 'g1 <a>+<b>' (first order shared by
    several lattices) or 'g<order>'."""
    if order == 1:
        return "g1 " + "+".join(layers)
    return f"g{order}"


def group_preference(group, layer_names):
    """Preferred colour of a legend group (the paper colours: one per layer for g1, one per order)."""
    if group.startswith("g1 "):
        layers = group[3:].split("+")
        if len(layers) == 1 and layers[0] in layer_names:
            return LAYER_COLORS[layer_names.index(layers[0]) % len(LAYER_COLORS)]
        return SHARED_COLOR
    return order_color(max(int(group[1:]), 2))


def group_colors(groups, layer_names):
    """{group: colour} for the legend groups of one figure (sorted by order, then name), all clearly different."""
    def key(g):
        return (1 if g.startswith("g1 ") else int(g[1:]), layer_names.index(g[3:]) if g[3:] in layer_names else 99, g)
    ordered = sorted(set(groups), key=key)
    return dict(zip(ordered, distinct_colors([group_preference(g, layer_names) for g in ordered])))


def _plt():
    import matplotlib.pyplot as plt
    return plt


def new_figure(figsize, pyplot=True, nrows=1, ncols=1):
    """(fig, axes) with pyplot, or a matplotlib.figure.Figure that does not touch the pyplot state (threads, GUI)."""
    if pyplot:
        return _plt().subplots(nrows, ncols, figsize=figsize)
    from matplotlib.figure import Figure
    fig = Figure(figsize=figsize)
    return fig, fig.subplots(nrows, ncols)


def image_limits(data, percentiles=(0.5, 99.5)):
    """Colour limits of a real-space map: the given percentiles (as in an STM display)."""
    lo, hi = np.percentile(data, percentiles)
    return float(lo), float(hi)


def fft_crop(log_power, kx, ky, kmax):
    """Part of a Fourier power map with |kx|, |ky| <= kmax: (crop, kx_crop, ky_crop)."""
    sx, sy = np.abs(kx) <= kmax, np.abs(ky) <= kmax
    return log_power[np.ix_(sy, sx)], kx[sx], ky[sy]


def fft_limits(crop, contrast=(55, 99.95), dynamic_range=12.0):
    """
    Grey-scale limits of a log Fourier power map: the percentiles `contrast`, limited to `dynamic_range` e-folds
    below the strongest peak (hides the ringing of the window around very strong peaks of clean simulations).
    """
    lo, hi = np.percentile(crop, contrast)
    lo = max(lo, crop.max() - dynamic_range)
    return float(lo), float(max(hi, lo + 1e-9))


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
    lo, hi = image_limits(data, percentiles)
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


def show_fft(ax, log_power, kx, ky, kmax, contrast=(55, 99.95), dynamic_range=12.0, cmap="gray_r"):
    """
    Fourier power (log scale, inverted grey) in |kx|, |ky| <= kmax, framed, with a k-range label.

    The grey scale spans the percentiles `contrast` of the shown region, limited to `dynamic_range` e-folds below
    the strongest peak (hides the ringing of the window around very strong peaks of clean simulations).
    """
    crop, kxs, kys = fft_crop(log_power, kx, ky, kmax)
    lo, hi = fft_limits(crop, contrast, dynamic_range)
    ax.imshow(crop, origin="lower", extent=(kxs[0], kxs[-1], kys[0], kys[-1]), cmap=cmap,
              vmin=lo, vmax=hi, interpolation="nearest")
    ax.set_xlim(-kmax, kmax)
    ax.set_ylim(-kmax, kmax)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(1.6)
    ax.set_xlabel(f"|k$_x$|, |k$_y$| ≤ {kmax:.2f} Å$^{{-1}}$", fontsize=7, color="0.3", labelpad=2)


def harmonic_color(row, layer_names, colors=None):
    """Colour of a harmonic (row of a HarmonicTable); colors: the {group: colour} of the figure (group_colors)."""
    group = group_of(row["order"], row["layers"])
    if colors is not None and group in colors:
        return colors[group]
    return distinct_colors([group_preference(group, layer_names)], reserved=())[0]


def harmonic_label(row):
    if row["order"] == 1:
        return "g$_1$ " + "+".join(row["layers"])
    return f"g$_{row['order']}$"


def mark_harmonics(ax, table, layer_names, kmax, min_amplitude=0.01, max_order=None, size=60, lw=1.3, legend=True):
    """Open circles at +-q of every harmonic of a HarmonicTable, coloured by layer (first order) or order; every
    legend group of the figure gets its own colour."""
    seen = {}
    rows = [r for r in table if r["amplitude"] >= min_amplitude and (max_order is None or r["order"] <= max_order)]
    colors = group_colors([group_of(r["order"], r["layers"]) for r in rows], layer_names)
    for r in sorted(rows, key=lambda r: -r["order"]):            # lowest order drawn on top
        color = harmonic_color(r, layer_names, colors)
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


def plot_simulation(sim, kmax=None, min_amplitude=0.01, max_order=None, title=None, path=None, cmap="Blues_r",
                    fft_cmap="gray_r", pyplot=True):
    """
    Image and Fourier power of a Simulation, with the harmonics circled.

    pyplot=False builds a matplotlib.figure.Figure outside pyplot (safe in threads and in the GUI).
    """
    from .analysis import default_kmax
    names = [l.name for l in sim.system.layers]
    kmax = kmax or default_kmax(sim)
    fig, axs = new_figure((9.2, 4.4), pyplot, 1, 2)
    show_image(axs[0], sim.image, sim.extent, cmap=cmap)
    axs[0].set_title("simulated image", fontsize=10, loc="left")
    logp, kx, ky = sim.fft()
    show_fft(axs[1], logp, kx, ky, kmax, cmap=fft_cmap)
    mark_harmonics(axs[1], sim.harmonics(min_amplitude=min_amplitude), names, kmax, min_amplitude, max_order)
    axs[1].set_title("Fourier power and harmonics of the model", fontsize=10, loc="left")
    if title or sim.system.name:
        fig.suptitle(title or sim.system.name, fontsize=11)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def plot_comparison(image, sim, assignments=None, kmax=None, min_amplitude=0.01, max_order=None, title=None,
                    path=None, cmap="Blues_r", fft_cmap="gray_r", pyplot=True):
    """
    2 x 2 figure: measured image and its Fourier power with the harmonics of the model circled (top), simulation
    of the model on the same field of view and its Fourier power (bottom). Measured peaks that no harmonic
    explains are marked with red crosses.
    """
    from .analysis import fourier_power, level
    names = [l.name for l in sim.system.layers]
    data = level(image.data)
    ny, nx = data.shape
    extent = (0, nx * image.dx, 0, ny * image.dx)
    from .analysis import default_kmax
    kmax = kmax or default_kmax(sim, image.dx)
    harmonics = sim.harmonics(min_amplitude=min_amplitude)
    fig, axs = new_figure((9.4, 8.8), pyplot, 2, 2)
    show_image(axs[0, 0], data, extent, cmap=cmap)
    axs[0, 0].set_title("measurement", fontsize=10, loc="left")
    logp, kx, ky = fourier_power(data, image.dx)
    show_fft(axs[0, 1], logp, kx, ky, kmax, cmap=fft_cmap)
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
    show_image(axs[1, 0], sim.image, sim.extent, cmap=cmap)
    axs[1, 0].set_title("model (same field of view)", fontsize=10, loc="left")
    logp, kx, ky = sim.fft()
    show_fft(axs[1, 1], logp, kx, ky, kmax, cmap=fft_cmap)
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
