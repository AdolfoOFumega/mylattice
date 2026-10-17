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
    search_layer    orientation of a lattice seen only through the moire
    start_from_peaks  a starting system read off the peaks: lattice constants and angles of the visible lattices
                    from their first-order peaks, hidden lattices by search_layer (before a refinement)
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


def _shells(system):
    """{untied layer name: (n, 2) first-order wavevectors (+-) of the layer and of its superstructures}: a rotation
    and scale of a layer transform the peaks of its superstructures in the same way."""
    vectors = {l.name: np.asarray(lat.first_shell_neighbors, dtype=float).reshape(-1, 2)
               for l, lat in zip(system.layers, system.lattices())}
    root = {}
    for layer in system.layers:
        name = layer.name
        while system.layer(name).tie is not None:
            name = system.layer(name).tie["to"]
        root[layer.name] = name
    out = {l.name: [] for l in system.layers if l.tie is None}
    for layer in system.layers:
        out[root[layer.name]].append(vectors[layer.name])
    return {k: np.concatenate(v) if v else np.zeros((0, 2)) for k, v in out.items()}


def _family(G, s, delta, P, tol, kmax, streak=0.0):
    """Measured peaks (rows of P, half plane) matching the vectors s R(delta) G: {peak index: (g, sign)}, and the
    number of predicted vectors (one per +-pair) that can be detected: inside kmax and outside the band
    |kx| <= streak that find_peaks leaves out (scan-line streak)."""
    c, sn = np.cos(delta), np.sin(delta)
    V = s * (G @ np.array([[c, sn], [-sn, c]]))
    matched, expected = {}, 0
    for g, v in zip(G, V):
        if np.hypot(*v) > kmax or not (v[1] > 1e-12 or (abs(v[1]) <= 1e-12 and v[0] > 0)) or abs(v[0]) <= streak:
            continue                                     # one of +-v (the half plane of the peak table)
        expected += 1
        d_plus, d_minus = np.hypot(*(P - v).T), np.hypot(*(P + v).T)
        d = np.minimum(d_plus, d_minus)
        k = int(np.argmin(d))
        if d[k] <= tol and k not in matched:
            matched[k] = (g, 1.0 if d_plus[k] <= d_minus[k] else -1.0)
    return matched, expected


def _explained(system, K, weight, tol, max_order=3, min_amplitude=0.01, by_order=False):
    """Weighted fraction of the measured peaks K that a harmonic of the system explains (within tol). by_order:
    each peak counts 1 / (lowest order of the harmonics that explain it), so that the strong peaks are expected
    at low orders (this separates a lattice from its moire twins, which put the strong peaks at higher orders)."""
    table = system.harmonics(min_amplitude=min_amplitude).filter(max_order=max_order)
    H = table.q_vectors
    if not len(H) or not len(K):
        return 0.0
    D = np.minimum(np.hypot(K[:, None, 0] - H[None, :, 0], K[:, None, 1] - H[None, :, 1]),
                   np.hypot(K[:, None, 0] + H[None, :, 0], K[:, None, 1] + H[None, :, 1]))
    if not by_order:
        return float(weight[D.min(axis=1) <= tol].sum() / weight.sum())
    order = np.array([r["order"] for r in table], dtype=float)
    lowest = np.where(D <= tol, order[None, :], np.inf).min(axis=1)
    credit = np.where(np.isfinite(lowest), 1.0 / np.maximum(lowest, 1.0), 0.0)
    return float((weight * credit).sum() / weight.sum())


def _hexagonal_support(P, w, res, mask):
    """Weight of the peaks (rows of P where mask) that have a partner at +-60 deg and the same |k| (within 1.5
    resolution steps): how regular the hexagonal families of the peak set are."""
    c, s = np.cos(np.pi / 3), np.sin(np.pi / 3)
    total = 0.0
    for k in np.where(mask)[0]:
        for sign in (1.0, -1.0):
            v = np.array([c * P[k, 0] - sign * s * P[k, 1], sign * s * P[k, 0] + c * P[k, 1]])
            d = np.minimum(np.hypot(*(P - v).T), np.hypot(*(P + v).T))
            d[k] = np.inf
            if d.min() <= 1.5 * res:
                total += w[k]
                break
    return total


def scan_distortion(peaks, max_anisotropy=0.15, top=24, candidates=12):
    """
    Linear distortion of the Fourier peaks by the scan drift, from the hexagonal families of peaks: three peaks
    k1, k2, k3 with k1 +- k2 +- k3 = 0 (true for the first shell of a hexagonal lattice under any linear
    distortion) give a candidate, the square root of their second-moment tensor normalized to unit determinant
    (it maps a regular family onto them; rotation and isotropic scale are left to the lattices). The candidate (or
    no distortion) that makes the whole peak set most regular (peaks with a partner at +-60 deg and the same |k|)
    is kept, so that peaks of different rings that happen to add up do not fake a drift.

    Returns (D (2, 2) symmetric with det 1, anisotropy: ratio of its eigenvalues - 1); D = identity when no
    distortion makes the peaks more regular. Undistorted peaks: k @ inv(D).T.
    """
    P = peaks.q_vectors
    res = peaks.resolution
    if len(P) < 3:
        return np.eye(2), 0.0
    w = np.log(np.maximum(peaks["snr"], 1.0))
    qn = np.hypot(*P.T)
    idx = [k for k in np.argsort(-w) if qn[k] > 8 * res][:top]
    found = []
    signs = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            for c in range(b + 1, len(idx)):
                i, j, k = idx[a], idx[b], idx[c]
                q = qn[[i, j, k]]
                if q.max() / q.min() > 1 + 2 * max_anisotropy:
                    continue
                if min(np.hypot(*(P[i] + s1 * P[j] + s2 * P[k])) for s1, s2 in signs) > 1.5 * res:
                    continue
                K = P[[i, j, k]]
                vals, vecs = np.linalg.eigh(K.T @ K)
                if vals.min() <= 0:
                    continue
                root = vecs @ np.diag(np.sqrt(vals)) @ vecs.T
                D = root / np.sqrt(np.linalg.det(root))
                ev = np.linalg.eigvalsh(D)
                anisotropy = float(ev.max() / ev.min() - 1)
                if anisotropy <= max_anisotropy:
                    found.append((float(w[[i, j, k]].sum() * (q.mean() / res) ** 2), D, anisotropy))
    found.sort(key=lambda t: -t[0])
    mask = qn > 8 * res
    best = (np.eye(2), 0.0)
    best_support = _hexagonal_support(P, w, res, mask)
    for _, D, anisotropy in found[:candidates]:
        support = _hexagonal_support(P @ np.linalg.inv(D).T, w, res, mask)
        if support > best_support * 1.05 + 1e-9:          # clearly more regular than without (or the best so far)
            best, best_support = (D, anisotropy), support
    return best


def _undistorted(peaks, D):
    """A PeakTable with the peaks mapped by inv(D) (the scan drift removed)."""
    if np.allclose(D, np.eye(2)):
        return peaks
    inv = np.linalg.inv(D)
    rows = []
    for r in peaks:
        kx, ky = inv @ np.array([r["kx"], r["ky"]])
        if ky < 0 or (abs(ky) <= 1e-12 and kx < 0):
            kx, ky = -kx, -ky
        q = float(np.hypot(kx, ky))
        rows.append(dict(r, kx=float(kx), ky=float(ky), q=q, period=2 * np.pi / q,
                         angle=float(np.degrees(np.arctan2(ky, kx)) % 180.0)))
    return PeakTable(rows, peaks.resolution)


def _hypotheses(G, P, qn, weight, resolution, rel_a, kmax, min_fraction, top=3):
    """Rotations and scales of a layer (with its superstructures) that map its first-order vectors G onto a family
    of measured peaks; the best `top`, most complete and tightest first."""
    norms = np.hypot(*G.T)
    found = {}
    for k in np.argsort(-weight)[:40]:
        for g, gn in zip(G, norms):
            scale = qn[k] / gn
            if abs(scale - 1) > rel_a:
                continue
            delta = np.arctan2(P[k, 1], P[k, 0]) - np.arctan2(g[1], g[0])
            tol = max(1.5 * resolution, 0.008 * qn[k])
            matched, expected = _family(G, scale, delta, P, tol, kmax, streak=2.5 * resolution)
            if len(matched) < max(1, int(np.ceil(min_fraction * max(expected, 1) - 1e-9))):
                continue
            key = frozenset(matched)
            if key in found:
                continue
            gc = np.array([complex(*g_) for g_, _ in matched.values()])
            pc = np.array([sign * complex(*P[m]) for m, (_, sign) in matched.items()])
            z = (pc * np.conj(gc)).sum() / (np.abs(gc) ** 2).sum()          # least squares p = s e^{i d} g
            residual = float(np.sqrt(np.mean(np.abs(pc - z * gc) ** 2))) / resolution
            found[key] = {"s": float(abs(z)), "delta": float(np.angle(z)), "n": len(matched), "expected": expected,
                          "residual": residual, "weight": float(weight[list(matched)].sum()), "peaks": key}
    ranked = sorted(found.values(), key=lambda h: (-h["n"] / max(h["expected"], 1), h["residual"], -h["weight"]))
    return ranked[:top]


def start_from_peaks(image, system, peaks=None, rel_a=0.10, snr=8.0, search_hidden=True, min_fraction=0.5,
                     drift=True):
    """
    A starting system for a refinement, read off the Fourier peaks of a measured image.

    Visible lattices: for every untied layer whose first-order peaks (or those of its superstructures, e.g. a CDW)
    are in the image, with |g1| within +-rel_a of the value of the system, the whole family of peaks is matched
    with one rotation and scale, which give its lattice constant and orientation by least squares. Several
    candidate families per layer are compared jointly: the combination that lets the model explain the most
    measured peaks is kept (this separates the first-order peaks from nearby moire satellites and cross terms,
    and the layers of nearly equal lattice constant, as graphene/hBN or twisted bilayers). Hidden lattices (no
    first-order peaks): their orientation from the peaks they produce through the moire (search_layer), the visible
    layers being already set. Amplitudes, beta, gamma and z are kept (the refinement fits them). With drift, the
    linear distortion of the scan (scan_distortion) is removed from the peaks first.

    Parameters
    ----------
    image : STMImage
    system : Heterostructure with the layers, approximate lattice constants (e.g. of the database) and amplitudes
    peaks : PeakTable, optional (default: find_peaks(image, snr, kmax=1.3 |g1|))
    rel_a : relative window of the lattice constants around the values of the system
    snr : threshold of find_peaks
    search_hidden : orient the hidden lattices with search_layer
    min_fraction : smallest fraction of the first-order peaks of a lattice that must be found
    drift : remove the linear distortion of the scan (drift) from the peaks first

    Returns
    -------
    (Heterostructure, report): report is a list of dicts per untied layer {'layer', 'method' ('peaks',
    'moire search' or 'kept'), 'a_start', 'a', 'angle_start', 'angle', 'peaks' (number used), 'score'}; every
    entry also holds the weighted fraction of the measured peaks that the start explains ('explained') and the
    anisotropy of the scan distortion that was removed ('distortion').
    """
    import itertools
    from .heterostructure import ANGLE_PERIOD
    shells = _shells(system)
    longest = max((float(np.hypot(*G.T).max()) for G in shells.values() if len(G)), default=0.0)
    nyquist = np.pi / image.dx
    kmax = float(min(0.98 * nyquist, 1.3 * longest * (1 + rel_a))) if longest else 0.98 * nyquist
    if peaks is None:
        peaks = find_peaks(image, snr=snr, kmax=kmax)
    distortion = 0.0
    if drift and len(peaks) >= 3:
        D, distortion = scan_distortion(peaks)
        peaks = _undistorted(peaks, D)
    P = peaks.q_vectors
    untied = [l for l in system.layers if l.tie is None]
    report = {l.name: {"layer": l.name, "method": "kept", "a_start": l.a, "a": l.a, "angle_start": l.angle,
                       "angle": l.angle, "peaks": 0, "score": None} for l in untied}
    out = system.copy()
    if not len(P):
        for r in report.values():
            r.update(explained=0.0, distortion=distortion)
        return out, list(report.values())
    weight = np.log(np.maximum(peaks["snr"], 1.0))
    qn = np.hypot(*P.T)
    tol = 2.5 * peaks.resolution
    max_order = min(system.order, 3)
    options = {}
    for layer in untied:
        G = shells[layer.name]
        if len(G):
            options[layer.name] = _hypotheses(G, P, qn, weight, peaks.resolution, rel_a, kmax, min_fraction)
    names = [n for n in options if options[n]]

    def apply(target_system, name, h):
        layer, t = system.layer(name), target_system.layer(name)
        period = ANGLE_PERIOD.get(layer.lattice_type, 360.0)
        d = (np.degrees(h["delta"]) + period / 2) % period - period / 2      # the equivalent nearest the start
        t.a = float(layer.a / h["s"])
        if t.b is not None:
            t.b = float(layer.b / h["s"])
        t.angle = float(layer.angle + d)

    amplitude = {l.name: l.amplitude for l in untied}
    low = system.copy()
    low.order = max_order                                # scoring with the strongest harmonics only (fast)

    def same_kind(a, b):
        la, lb = system.layer(a), system.layer(b)
        return la.lattice_type == lb.lattice_type and (la.material == lb.material if la.material and lb.material
                                                       else abs(la.a / lb.a - 1) < 0.02)

    def same_material_constant(name, chosen):
        """Lattice constant of a visible layer of the same kind (twisted homobilayers), or None."""
        for other, h in chosen.items():
            if other != name and h is not None and h.get("kind") == "peaks" and same_kind(name, other):
                return system.layer(other).a / h["s"]
        return None

    def moire_search(name, base, twin_a):
        """Orientation (and lattice constant) of a layer from the peaks it makes through the moire, the other
        layers as in `base`: a full-period search, then a local search of angle and lattice constant."""
        trial = base.copy()                              # the full order: hidden lattices show in weak harmonics
        if twin_a is not None:
            trial.layer(name).a = float(twin_a)
        try:
            found = search_layer(image, trial, name, peaks=peaks, top=1, max_order=max_order)
            if not found or found[0]["score"] <= 0:
                return None
            a0, t0 = trial.layer(name).a, found[0]["angle"]
            span = 0.0 if twin_a is not None else 0.03
            local = search_layer(image, trial, name, peaks=peaks, top=1, max_order=max_order,
                                 angles=t0 + np.arange(-0.6, 0.601, 0.05),
                                 a_values=a0 * (1 + np.arange(-span, span + 1e-9, 0.0025)) if span else None)
            if local and local[0]["score"] >= found[0]["score"]:
                found = local
        except ValueError:
            return None
        return {"kind": "moire", "angle": float(found[0]["angle"]), "a": float(found[0]["a"]), "n": 0,
                "peaks": frozenset(), "score": float(found[0]["score"]), "explained": int(found[0]["explained"])}

    for name in names:
        for h in options[name]:
            h["kind"] = "peaks"
    # layers without a complete and tight family of their own peaks: their orientation from the moire as one more
    # candidate (the other layers on their best family), so that a weak family of satellites does not win only
    # because the alternative was left at the starting angle
    if search_hidden:
        base = system.copy()
        for name in names:
            apply(base, name, options[name][0])
        for layer in untied:
            name = layer.name
            if name not in options:
                continue
            if any(h["n"] >= h["expected"] and h["residual"] <= 0.3 for h in options[name]):
                continue
            twin_a = same_material_constant(name, {n: options[n][0] for n in names if n != name})
            alt = moire_search(name, base, twin_a)
            if alt is not None:
                options[name] = options[name] + [alt]
        names = [n for n in options if options[n]]

    def apply_any(target_system, name, h):
        if h.get("kind") == "moire":
            t = target_system.layer(name)
            t.a, t.angle = float(h["a"]), float(h["angle"])
        else:
            apply(target_system, name, h)

    def score_any(combo):
        chosen = [(name, h) for name, h in zip(names, combo) if h is not None]
        trial = low.copy()
        for name, h in chosen:
            apply_any(trial, name, h)
        score = _explained(trial, P, weight, tol, max_order, by_order=True)
        score -= 0.05 * sum(max(0.0, abs(h["s"] - 1) - 0.05) / rel_a for _, h in chosen if h.get("kind") == "peaks")
        fam = [(n, h) for n, h in chosen if h.get("kind") == "peaks"]
        pairs = [(a, b) for a, b in itertools.combinations(fam, 2) if amplitude[a[0]] != amplitude[b[0]]]
        if pairs:
            strength = lambda h: h["weight"] / h["n"]  # noqa: E731
            agree = sum((amplitude[a[0]] > amplitude[b[0]]) == (strength(a[1]) > strength(b[1])) for a, b in pairs)
            score += 0.01 * agree / len(pairs)
        return score

    def swap_any(combo):
        chosen = dict(zip(names, combo))
        for i in names:
            for j in names:
                hi, hj = chosen[i], chosen[j]
                if (i != j and (hi is None or hi.get("kind") == "moire") and hj is not None and hj.get("kind") ==
                        "peaks" and amplitude[i] > amplitude[j] and same_kind(i, j)
                        and any(h.get("kind") == "peaks" and h["peaks"] == hj["peaks"] for h in options[i])):
                    return True
        return False

    best, best_score = (), -np.inf
    for combo in itertools.product(*[options[n] + [None] for n in names]):   # None: the layer is not visible
        taken = [h["peaks"] for h in combo if h is not None and h.get("kind") == "peaks"]
        if taken and sum(len(t) for t in taken) != len(frozenset().union(*taken)):
            continue                                     # two layers on the same peaks
        if swap_any(combo):
            continue
        score = score_any(combo)
        if score > best_score + 1e-12:
            best, best_score = combo, score
    chosen = dict(zip(names, best)) if best else {}
    for name, h in chosen.items():
        if h is None:
            continue
        apply_any(out, name, h)
        if h.get("kind") == "moire":
            report[name].update(method="moire search", a=out.layer(name).a, angle=out.layer(name).angle,
                                score=h["score"], peaks=h["explained"])
        else:
            report[name].update(method="peaks", a=out.layer(name).a, angle=out.layer(name).angle, peaks=h["n"],
                                score=h["n"] / max(h["expected"], 1))
    if search_hidden:                                    # the moire layers again with the final visible layers,
        for layer in untied:                             # and the layers without any candidate
            entry = report[layer.name]
            if entry["method"] == "peaks":
                continue
            twin_a = same_material_constant(layer.name, {n: h for n, h in chosen.items() if h is not None})
            alt = moire_search(layer.name, out, twin_a)
            if alt is not None:
                t = out.layer(layer.name)
                t.a, t.angle = alt["a"], alt["angle"]
                entry.update(method="moire search", a=t.a, angle=t.angle, score=alt["score"], peaks=alt["explained"])
    final = out.copy()
    final.order = max_order
    explained = _explained(final, P, weight, tol, max_order)
    rows = [report[l.name] for l in untied]
    for r in rows:
        r["explained"] = explained
        r["distortion"] = distortion
    return out, rows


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
