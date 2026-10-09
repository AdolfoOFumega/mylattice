"""Loading experimental STM images and putting them on the training grid.

Rendered figures (PNG/JPG) are converted back to a scalar height map by inverting
their colormap; a burned-in scale bar gives the pixel size. Images are stored with
y increasing upward (row 0 at the bottom), as the densities of mylattice.
"""
import os

import numpy as np
from scipy import ndimage

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


class STMImage:
    """Scalar image (rows = y, upward) with pixel size dx (Angstrom) and metadata."""

    def __init__(self, data, dx, meta=None):
        self.data = np.asarray(data, dtype=float)
        self.dx = float(dx)
        self.meta = meta or {}

    @property
    def shape(self):
        return self.data.shape

    @property
    def size(self):
        """(height, width) in Angstrom."""
        return self.data.shape[0] * self.dx, self.data.shape[1] * self.dx

    def __repr__(self):
        h, w = self.size
        return f"STMImage({self.data.shape[1]}x{self.data.shape[0]} px, dx={self.dx:.4f} A, {w:.1f}x{h:.1f} A)"


def luminance(rgb):
    """Rec. 709 luma of an (H, W, 3) array in [0, 1]."""
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


def rgb_to_scalar(rgb, colormap="luminance"):
    """
    Invert the colormap of a rendered image.

    Parameters
    ----------
    rgb : array (H, W, 3) in [0, 1]
    colormap : str
        'luminance' (any colormap monotonic in luminance), 'arclength' (position along the
        path of the image colours sorted by luminance), or the name of a matplotlib colormap
        (nearest colour of its lookup table).

    Returns
    -------
    values : array (H, W) in [0, 1]
    """
    rgb = np.asarray(rgb, dtype=float)
    if colormap == "luminance":
        return luminance(rgb)
    flat = rgb.reshape(-1, 3)
    if colormap == "arclength":
        colors, inverse = np.unique(np.round(flat, 4), axis=0, return_inverse=True)
        order = np.argsort(luminance(colors), kind="stable")
        path = colors[order]
        if len(path) > 5:
            path = ndimage.uniform_filter1d(path, size=5, axis=0, mode="nearest")
        steps = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        position = np.empty(len(colors))
        position[order] = steps / max(steps[-1], 1e-12)
        return position[inverse.reshape(-1)].reshape(rgb.shape[:2])
    import matplotlib
    from scipy.spatial import cKDTree
    lut = matplotlib.colormaps[colormap](np.linspace(0, 1, 256))[:, :3]
    _, index = cKDTree(lut).query(flat)
    return (index / 255.0).reshape(rgb.shape[:2])


def detect_scale_bar(rgb, bottom_fraction=0.2, min_length=20, tol=0.03):
    """
    Find a pure white (or black) horizontal scale bar near the bottom of a rendered image.

    Returns a dict with 'rows' (first, last), 'cols' (first, last), 'length_px' and 'color',
    or None if no bar is found.
    """
    H = rgb.shape[0]
    start = int(H * (1 - bottom_fraction))
    best = None
    for color, mask in (("white", np.all(rgb > 1 - tol, axis=-1)), ("black", np.all(rgb < tol, axis=-1))):
        for r in range(start, H):
            row = mask[r]
            if not row.any():
                continue
            padded = np.r_[0, row.astype(int), 0]
            edges = np.flatnonzero(np.diff(padded))
            runs = edges[1::2] - edges[::2]
            k = np.argmax(runs)
            if runs[k] >= min_length and (best is None or runs[k] > best["length_px"]):
                best = {"rows": (r, r), "cols": (int(edges[2 * k]), int(edges[2 * k + 1] - 1)),
                        "length_px": int(runs[k]), "color": color}
    if best is None:
        return None
    r0 = r1 = best["rows"][0]
    c0, c1 = best["cols"]
    mask = np.all(rgb > 1 - tol, axis=-1) if best["color"] == "white" else np.all(rgb < tol, axis=-1)
    while r0 - 1 >= 0 and mask[r0 - 1, c0:c1 + 1].mean() > 0.9:
        r0 -= 1
    while r1 + 1 < H and mask[r1 + 1, c0:c1 + 1].mean() > 0.9:
        r1 += 1
    best["rows"] = (r0, r1)
    return best


def load_image(path, scan_size=None, scale_bar_length=None, colormap="luminance", origin="upper", crop=None):
    """
    Load an STM image as an STMImage (y upward).

    Parameters
    ----------
    path : str
        PNG/JPG/TIF (rendered image), .npz (data + dx, y upward, e.g. from `synth`),
        .npy (height map) or mylattice STM_density.txt.
    scan_size : float, optional
        Width of the full image in Angstrom (before cropping).
    scale_bar_length : float, optional
        Length in Angstrom of a burned-in scale bar (rendered images); sets the pixel size.
    colormap : str
        See rgb_to_scalar.
    origin : 'upper' or 'lower'
        Row 0 of the file is the top ('upper', image files) or the bottom of the scan.
    crop : dict, optional
        {'rows': [r0, r1], 'cols': [c0, c1]} in file pixel coordinates (before flipping).
    """
    ext = os.path.splitext(path)[1].lower()
    meta = {"path": os.path.abspath(path)}
    if ext in IMAGE_EXTENSIONS:
        from PIL import Image
        with Image.open(path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=float) / 255.0
        data = rgb_to_scalar(rgb, colormap)
        meta["colormap"] = colormap
        if scale_bar_length is not None:
            bar = detect_scale_bar(rgb)
            if bar is None:
                raise ValueError(f"No scale bar found in {path}; give scan_size instead")
            meta["scale_bar"] = bar
            dx = scale_bar_length / bar["length_px"]
        elif scan_size is not None:
            dx = scan_size / data.shape[1]
        else:
            raise ValueError("Rendered images need scan_size or scale_bar_length")
    elif ext == ".npz":
        with np.load(path) as f:
            data = f["data"]
            dx = float(f["dx"])
        origin = "lower"
    elif ext == ".npy":
        data = np.load(path)
        if scan_size is None:
            raise ValueError(".npy images need scan_size")
        dx = scan_size / data.shape[1]
    elif ext == ".txt":
        table = np.loadtxt(path)
        n = int(round(np.sqrt(len(table))))
        data = table[:, 2].reshape(n, n)
        dx = table[1, 0] - table[0, 0]
        origin = "lower"
    else:
        raise ValueError(f"Unsupported image format {ext!r}")

    if crop:
        r0, r1 = crop.get("rows", [0, data.shape[0]])
        c0, c1 = crop.get("cols", [0, data.shape[1]])
        data = data[r0:r1, c0:c1]
        meta["crop"] = {"rows": [r0, r1], "cols": [c0, c1]}
    if origin == "upper":
        data = data[::-1]
    meta["origin"] = origin
    return STMImage(data.copy(), dx, meta)


def to_grid(image, grid):
    """
    Resample the central part of an STMImage onto a Grid (antialiased cubic interpolation).

    The grid must fit inside the image. Returns an (n, n) array.
    """
    H, W = image.shape
    factor = grid.dx / image.dx
    data = image.data
    if factor > 1:
        data = ndimage.gaussian_filter(data, sigma=0.5 * np.sqrt(factor ** 2 - 1))
    coords = (np.arange(grid.n) - 0.5 * (grid.n - 1)) * grid.dx / image.dx
    u = coords + 0.5 * (W - 1)
    v = coords + 0.5 * (H - 1)
    if u.min() < -0.5 or u.max() > W - 0.5 or v.min() < -0.5 or v.max() > H - 0.5:
        raise ValueError(f"{grid} ({grid.size:.1f} A) does not fit in {image}")
    V, U = np.meshgrid(v, u, indexing="ij")
    return ndimage.map_coordinates(data, [V, U], order=3, mode="nearest")


def experiment_image(config, path=None):
    """Load the experimental image of a config (path overrides experiment.path)."""
    spec = config.experiment
    path = path or spec.get("path")
    if not path:
        raise ValueError("No experimental image: set experiment.path or pass a path")
    if os.path.splitext(path)[1].lower() in (".npz", ".txt"):
        return load_image(os.path.expandvars(path))
    bar = spec.get("scale_bar", {})
    return load_image(os.path.expandvars(path), scan_size=spec.get("scan_size"),
                      scale_bar_length=bar.get("length_A") if bar else None,
                      colormap=spec.get("colormap", "luminance"), origin=spec.get("origin", "upper"),
                      crop=spec.get("crop"))


def extract_svg_images(svg_path, out_dir):
    """
    Save the raster images embedded in an SVG (base64 data URIs) as files.

    Returns a list of (path, width, height) of the extracted images, in document order.
    """
    import base64
    import re
    from PIL import Image
    with open(svg_path) as f:
        text = f.read()
    pattern = re.compile(r'href\s*=\s*"data:image/(png|jpe?g);base64,([^"]+)"')
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(svg_path))[0]
    out = []
    for i, (fmt, data) in enumerate(pattern.findall(text)):
        ext = "jpg" if fmt.startswith("jp") else "png"
        path = os.path.join(out_dir, f"{base}_{i}.{ext}")
        data = "".join(data.split())
        try:
            raw = base64.b64decode(data + "=" * (-len(data) % 4))
            with open(path, "wb") as f:
                f.write(raw)
            with Image.open(path) as im:
                im.load()                               # decode fully: truncated blobs raise here
                out.append((path, im.width, im.height))
        except Exception as err:                       # malformed blob: skip it
            if os.path.exists(path):
                os.remove(path)
            print(f"skipped embedded image {i} of {svg_path}: {err}")
    return out
