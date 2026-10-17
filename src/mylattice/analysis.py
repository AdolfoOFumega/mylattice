"""
Analysis of measured STM images with a mylattice model.

    from mylattice import Heterostructure, analysis
    image = analysis.load("scan.sxm", channel="Z")                 # or a PNG with size=..., a Createc .dat, ...
    system = Heterostructure.from_file("my_system.yaml")
    result = analysis.compare(image, system, out="comparison")     # figure + table of identified peaks

Functions
    load            read an experimental image (see mylattice.io.load_image for the formats)
    level           plane and line levelling (as in STM software)
    fourier_power   logarithm of the windowed Fourier power, k in 1/Angstrom (radians, q = 2 pi / period)
    find_peaks      peaks of the measured Fourier power that stand out of the background
    assign_peaks    label every measured peak with the closest harmonic of a model (order, layers, kind)
    compare         all of the above, with a figure and CSV tables
"""
import csv
import os

import numpy as np
from scipy import ndimage

from .io import STMImage, load_image


def load(path, size=None, channel=0, scale_bar=None, colormap="luminance", origin="upper", crop=None):
    """
    Read an experimental image as an STMImage (attributes data (y upward), dx, meta).

    Parameters
    ----------
    path : str
        Createc .dat, Nanonis .sxm, .npy/.npz, text matrix (.txt/.asc/.csv) or a rendered PNG/JPG/TIF.
    size : float, optional
        Width of the image in Angstrom. Needed for .npy, text matrices without a header and rendered images
        without scale bar; for raw files it replaces the nominal size from the file (e.g. a size calibrated with a
        known lattice).
    channel : int or str
        Channel of a raw file (Createc: index; Nanonis: index or name such as 'Z' or 'Z backward').
    scale_bar : float, optional
        Length (Angstrom) of a scale bar burned into a rendered image, to read the pixel size from it.
    colormap : str
        Colormap of a rendered image ('luminance' for any map monotonic in brightness, 'arclength', or a
        matplotlib name such as 'viridis').
    origin : 'upper' or 'lower'
        First row of an image file/array at the top (default) or at the bottom of the scan.
    crop : dict, optional
        {'rows': [r0, r1], 'cols': [c0, c1]} in file pixels.
    """
    import warnings
    image = load_image(path, scan_size=size, scale_bar_length=scale_bar, colormap=colormap, origin=origin,
                       crop=crop, channel=channel)
    width = image.data.shape[1] * image.dx
    if image.dx < 0.02 or width < 5.0 or width > 1e5:
        warnings.warn(f"{os.path.basename(path)}: {image.dx:.4g} A per pixel ({width:.4g} A wide) is unusual for an "
                      f"STM image; sizes are in Angstrom (1 nm = 10 A)", stacklevel=2)
    return image


def _data(image):
    if isinstance(image, STMImage):
        return image.data, image.dx
    raise TypeError("expected an STMImage (use mylattice.analysis.load)")


def level(data, plane=True, lines=True, fast_axis="x"):
    """Subtract a least-squares plane and the median of every scan line (fast axis x: rows)."""
    out = np.asarray(data, dtype=float).copy()
    if plane:
        ny, nx = out.shape
        Y, X = np.mgrid[:ny, :nx]
        A = np.c_[np.ones(out.size), X.ravel(), Y.ravel()]
        coef = np.linalg.lstsq(A, out.ravel(), rcond=None)[0]
        out -= (A @ coef).reshape(out.shape)
    if lines:
        out -= np.median(out, axis=1 if fast_axis == "x" else 0, keepdims=True)
    return out


def fourier_power(data, dx, window=True, pad=2):
    """
    Logarithm of the Fourier power of an image: (log_power, kx, ky).

    The image is centred and multiplied by a circular Tukey window (alpha 0.5) to reduce edge streaks, and zero
    padded `pad` times. k is in 1/Angstrom in radians (a period d gives |k| = 2 pi / d), the convention of the
    harmonic tables. log_power[j, i] belongs to (kx[i], ky[j]), with ky increasing upward like the image.
    """
    a = np.asarray(data, dtype=float)
    a = a - a.mean()
    ny, nx = a.shape
    if window:
        y = (np.arange(ny) - 0.5 * (ny - 1)) / (0.5 * ny)
        x = (np.arange(nx) - 0.5 * (nx - 1)) / (0.5 * nx)
        r = np.hypot(*np.meshgrid(x, y))
        alpha = 0.5
        w = np.where(r <= 1 - alpha, 1.0, 0.5 * (1 + np.cos(np.pi * (r - 1 + alpha) / alpha)))
        a = a * np.where(r <= 1, w, 0.0)
    F = np.fft.fftshift(np.fft.fft2(a, s=(pad * ny, pad * nx)))
    kx = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(pad * nx, d=dx))
    ky = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(pad * ny, d=dx))
    return np.log(np.abs(F) ** 2 + 1e-30), kx, ky


class PeakTable:
    """Measured Fourier peaks, strongest first, one entry per +-k pair (the member with its angle in [0, 180) deg):
    kx, ky, q, period, angle, snr."""

    def __init__(self, rows, resolution):
        self.rows = list(rows)
        self.resolution = resolution          # 2 pi / field of view (1/Angstrom)

    def __len__(self):
        return len(self.rows)

    def __iter__(self):
        return iter(self.rows)

    def __getitem__(self, i):
        if isinstance(i, str):
            return np.array([r[i] for r in self.rows], dtype=float)
        return self.rows[i]

    @property
    def q_vectors(self):
        return np.array([[r["kx"], r["ky"]] for r in self.rows]).reshape(-1, 2)

    def to_text(self, n=None, lattice_columns=False):
        """
        Aligned table. With lattice_columns, every peak is also read as a first-order peak of a lattice, giving
        the values to put in a system file: hexagonal lattice (triangular/honeycomb) a = 2 period / sqrt(3) and
        angle = peak angle - 30 deg (mod 60), square lattice a = period and angle = peak angle (mod 90), stripe
        a = period and angle = peak angle.
        """
        head = f"{'#':>3} {'|k| (1/A)':>9} {'period (A)':>10} {'angle':>6} {'peak/bg':>8}"
        if lattice_columns:
            head += f"   {'hexagonal: a':>12} {'angle':>6}   {'square: a':>9} {'angle':>6}"
        lines = [head, "-" * len(head)]
        for i, r in enumerate(self.rows[:n]):
            line = f"{i + 1:>3} {r['q']:9.4f} {r['period']:10.3f} {r['angle']:6.1f} {r['snr']:8.1f}"
            if lattice_columns:
                line += (f"   {2 * r['period'] / np.sqrt(3):12.4f} {(r['angle'] - 30.0) % 60.0:6.1f}"
                         f"   {r['period']:9.4f} {r['angle'] % 90.0:6.1f}")
            lines.append(line)
        return "\n".join(lines)

    def __str__(self):
        return self.to_text(30)

    def to_csv(self, path):
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["kx_1/A", "ky_1/A", "q_1/A", "period_A", "angle_deg", "peak_over_background"])
            for r in self.rows:
                w.writerow([f"{r['kx']:.6f}", f"{r['ky']:.6f}", f"{r['q']:.6f}", f"{r['period']:.4f}",
                            f"{r['angle']:.3f}", f"{r['snr']:.3g}"])
        return path


def _background(smooth, size=21, large=400):
    """Smooth background of a power map: median filter (size px) then Gaussian; on large maps the median is taken
    on a 2x downsampled map (window size / 2), about 15 times faster with the same smooth result."""
    ny, nx = smooth.shape
    if max(ny, nx) <= large:
        return ndimage.gaussian_filter(ndimage.median_filter(smooth, size=size, mode="nearest"), 3.0)
    h, w = ny // 2 * 2, nx // 2 * 2
    coarse = smooth[:h, :w].reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
    med = ndimage.median_filter(coarse, size=size // 2 + 1, mode="nearest")
    full = ndimage.zoom(med, (ny / med.shape[0], nx / med.shape[1]), order=1, mode="nearest")
    return ndimage.gaussian_filter(full, 3.0)


def find_peaks(image, snr=12.0, kmin=None, kmax=None, max_peaks=60, leveled=True, exclude_streak=True):
    """
    Peaks of the measured Fourier power that rise `snr` times above the local background.

    Parameters
    ----------
    image : STMImage
    snr : float
        Minimum ratio between the peak power and the smooth background (median filter) around it. The default
        (12) keeps the false detections from noise below about one per image; lower it to find weaker peaks,
        but check them by eye.
    kmin, kmax : float, optional
        Range of |k| (1/Angstrom); kmin defaults to 3 resolution steps (the region around k = 0 holds the slow
        background).
    max_peaks : int
    leveled : bool
        Level the image (plane and lines) first.
    exclude_streak : bool
        Ignore the narrow band |kx| < 2 resolution steps, where scan-line offsets and line levelling put a streak
        (fast scan axis along x).

    Returns
    -------
    PeakTable
    """
    data, dx = _data(image)
    if leveled:
        data = level(data)
    logp, kx, ky = fourier_power(data, dx, pad=2)
    power = np.exp(logp - logp.max())
    smooth = ndimage.gaussian_filter(power, 1.0)
    background = _background(smooth)
    ratio = smooth / np.maximum(background, 1e-300)
    local = smooth == ndimage.maximum_filter(smooth, size=7)
    KX, KY = np.meshgrid(kx, ky)
    K = np.hypot(KX, KY)
    resolution = 2 * np.pi / (max(data.shape) * dx)
    kmin = 3 * resolution if kmin is None else kmin
    sel = local & (ratio > snr) & (K > kmin)
    if exclude_streak:
        sel &= np.abs(KX) > 2 * resolution
    if kmax is not None:
        sel &= K <= kmax
    half = (KY > 1e-12) | ((np.abs(KY) <= 1e-12) & (KX > 0))      # one of +-k: angle in [0, 180) deg
    idx = np.argwhere(sel & half)
    order = np.argsort(-ratio[sel & half])[:max_peaks]
    rows = []
    for j, i in idx[order]:
        # sub-pixel position: centroid of the 3x3 neighbourhood
        j0, j1, i0, i1 = max(j - 1, 0), min(j + 2, len(ky)), max(i - 1, 0), min(i + 2, len(kx))
        w = smooth[j0:j1, i0:i1]
        cx = float((w * KX[j0:j1, i0:i1]).sum() / w.sum())
        cy = float((w * KY[j0:j1, i0:i1]).sum() / w.sum())
        q = float(np.hypot(cx, cy))
        rows.append({"kx": cx, "ky": cy, "q": q, "period": 2 * np.pi / q,
                     "angle": float(np.degrees(np.arctan2(cy, cx)) % 180.0), "snr": float(ratio[j, i])})
    return PeakTable(rows, resolution)


def assign_peaks(peaks, harmonics, tolerance=None):
    """
    Label every measured peak with the closest harmonic of a model (at +q or -q).

    Parameters
    ----------
    peaks : PeakTable (find_peaks)
    harmonics : HarmonicTable (Heterostructure.harmonics or Simulation.harmonics)
    tolerance : float, optional
        Largest distance (1/Angstrom) for a match; default 2.5 resolution steps of the image.

    Returns
    -------
    list of dicts: the measured peak (kx, ky, q, period, angle, snr) plus the matched harmonic ('label', 'order',
    'kind', 'layers', 'predicted_period', 'distance'), or label 'unassigned'.
    """
    tol = 2.5 * peaks.resolution if tolerance is None else tolerance
    H = harmonics.q_vectors
    out = []
    for r in peaks:
        row = dict(r)
        if len(H):
            k = np.array([r["kx"], r["ky"]])
            d = np.minimum(np.hypot(*(H - k).T), np.hypot(*(H + k).T))
            # among harmonics within the tolerance, prefer the lowest order, then the strongest
            cand = np.where(d <= tol)[0]
            if len(cand):
                best = min(cand, key=lambda c: (harmonics[c]["order"], -harmonics[c]["amplitude"]))
                h = harmonics[best]
                row.update(label=h["label"], order=h["order"], kind=h["kind"], layers="+".join(h["layers"]),
                           predicted_period=h["period"], distance=float(d[best]))
                out.append(row)
                continue
        row.update(label="unassigned", order=0, kind="", layers="", predicted_period=float("nan"),
                   distance=float("nan"))
        out.append(row)
    return out


def assignments_to_text(assignments, n=None):
    head = f"{'#':>3} {'period (A)':>10} {'angle':>6} {'peak/bg':>8} {'order':>5} {'kind':13} origin"
    lines = [head, "-" * len(head)]
    for i, r in enumerate(assignments[:n]):
        order = r["order"] if r["order"] else "-"
        lines.append(f"{i + 1:>3} {r['period']:10.3f} {r['angle']:6.1f} {r['snr']:8.1f} {order:>5} {r['kind']:13} "
                     f"{r['label']}")
    return "\n".join(lines)


def assignments_to_csv(assignments, path):
    cols = ["kx", "ky", "q", "period", "angle", "snr", "order", "kind", "layers", "label", "predicted_period",
            "distance"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kx_1/A", "ky_1/A", "q_1/A", "period_A", "angle_deg", "peak_over_background", "order", "kind",
                    "layers", "origin", "predicted_period_A", "distance_1/A"])
        for r in assignments:
            w.writerow([f"{r[c]:.6g}" if isinstance(r[c], float) else r[c] for c in cols])
    return path


def search_layer(image, system, layer, angles=None, a_values=None, peaks=None, min_amplitude=0.01, max_order=3,
                 snr=12.0, top=5):
    """
    Find the orientation (and lattice constant) of one layer from the peaks it produces in a measured image.

    Useful for a lattice that is not visible itself, e.g. a substrate seen only through the moire: every candidate
    angle (and lattice constant) of `layer` is scored by the measured peaks that the harmonics of the model explain
    (weighted by their strength), keeping the other layers fixed.

    Parameters
    ----------
    image : STMImage
    system : Heterostructure with the other layers already set
    layer : name of the layer to search
    angles : iterable of angles (deg); default: the full rotation period of the lattice in 0.1 deg steps
    a_values : iterable of lattice constants (A); default: the value of the system file only
    min_amplitude, max_order : harmonics of the model used to explain the peaks
    top : number of candidates returned

    Returns
    -------
    list of dicts {'angle', 'a', 'score', 'explained', 'total', 'mean_distance'}, best first: the score is the
    fraction of the total peak strength (log of peak/background) that the model explains; among equal scores the
    candidate whose harmonics land closest to the measured peaks (mean_distance, in units of the matching
    tolerance) comes first.
    """
    from .heterostructure import ANGLE_PERIOD
    target = system.layer(layer)
    if target.tie is not None:
        raise ValueError(f"{layer} is a superstructure: search its parent layer instead")
    peaks = find_peaks(image, snr=snr) if peaks is None else peaks
    if len(peaks) == 0:
        raise ValueError("no peaks found in the image (lower snr?)")
    K = peaks.q_vectors
    weight = np.log(np.maximum(peaks["snr"], 1.0))
    tol = 2.5 * peaks.resolution
    period = ANGLE_PERIOD.get(target.lattice_type, 60.0)
    angles = np.arange(0.0, period, 0.1) if angles is None else np.asarray(list(angles), dtype=float)
    a_values = [target.a] if a_values is None else list(a_values)
    results = []
    trial = system.copy()
    t = trial.layer(layer)
    for a in a_values:
        for angle in angles:
            t.a, t.angle = float(a), float(angle)
            table = trial.harmonics(min_amplitude=min_amplitude).filter(max_order=max_order)
            H = table.q_vectors
            if len(H) == 0:
                continue
            d = np.minimum(np.hypot(K[:, None, 0] - H[None, :, 0], K[:, None, 1] - H[None, :, 1]),
                           np.hypot(K[:, None, 0] + H[None, :, 0], K[:, None, 1] + H[None, :, 1])).min(axis=1)
            ok = d <= tol
            # tie-breaker among candidates explaining the same peaks: how close the harmonics land (0 = exactly)
            closeness = float((weight[ok] * d[ok]).sum() / max(weight[ok].sum(), 1e-12) / tol) if ok.any() else 1.0
            results.append({"angle": float(angle), "a": float(a), "score": float(weight[ok].sum() / weight.sum()),
                            "explained": int(ok.sum()), "total": len(K), "mean_distance": closeness})
    results.sort(key=lambda r: (-round(r["score"], 3), r["mean_distance"]))
    # keep distinct solutions (not neighbouring angles of the same one)
    best = []
    for r in results:
        if all(abs((r["angle"] - b["angle"] + period / 2) % period - period / 2) > 1.0 or abs(r["a"] - b["a"]) >
               0.01 * b["a"] for b in best):
            best.append(r)
        if len(best) == top:
            break
    return best


def default_kmax(sim, dx=None):
    """|k| range shown by default: 1.3 times the largest first-order wavevector of the model, within Nyquist."""
    first = [r["q"] for r in sim.harmonics(min_amplitude=1e-6) if r["order"] == 1]
    nyquist = min(sim.nyquist, np.pi / dx) if dx else sim.nyquist
    return float(min(nyquist, 1.3 * max(first))) if first else float(nyquist)


def compare(image, system, out=None, kmax=None, min_amplitude=0.01, max_order=None, snr=12.0, pixels=None,
            title=None):
    """
    Compare a measured image with a model: simulation on the same field of view, measured peaks, their
    assignment to the harmonics of the model, and a figure.

    Parameters
    ----------
    image : STMImage (see load) or a path (then loaded with default options)
    system : Heterostructure
    out : str, optional
        Folder for comparison.png, measured_peaks.csv, assignment.csv and the simulation files.
    kmax : float, optional
        Largest |k| shown in the Fourier panels (1/Angstrom).
    min_amplitude, max_order : which harmonics of the model are circled.
    snr : threshold of find_peaks.
    pixels : pixels of the simulation (default: those of the image, at most 512).

    Returns
    -------
    dict with 'simulation', 'peaks', 'assignments', 'figure'
    """
    from .plotting import plot_comparison
    if not isinstance(image, STMImage):
        image = load(image)
    ny, nx = image.data.shape
    width = nx * image.dx
    sim = system.simulate(size=width, pixels=pixels or min(nx, 512))
    if kmax is None:
        kmax = default_kmax(sim, image.dx)
    peaks = find_peaks(image, snr=snr, kmax=kmax)
    harmonics = sim.harmonics(min_amplitude=min(min_amplitude, 1e-3))
    assignments = assign_peaks(peaks, harmonics)
    fig = plot_comparison(image, sim, assignments, kmax=kmax, min_amplitude=min_amplitude, max_order=max_order,
                          title=title, path=os.path.join(out, "comparison.png") if out else None)
    if out:
        os.makedirs(out, exist_ok=True)
        peaks.to_csv(os.path.join(out, "measured_peaks.csv"))
        assignments_to_csv(assignments, os.path.join(out, "assignment.csv"))
        sim.save(out, prefix="simulation", figure=False)
    return {"simulation": sim, "peaks": peaks, "assignments": assignments, "figure": fig}
