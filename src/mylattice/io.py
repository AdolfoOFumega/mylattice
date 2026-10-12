"""Loading experimental STM images.

Supported formats (see load_image):
    raw data          Createc .dat, Nanonis .sxm
    arrays            .npy (with scan_size), .npz (data + dx), text matrices (.txt, .asc, .csv; e.g. Gwyddion or
                      WSxM ASCII export, with scan_size or a Gwyddion "# Width:" header)
    rendered figures  PNG/JPG/TIF/BMP: converted back to a scalar height map by inverting their colormap; a
                      burned-in scale bar or scan_size gives the pixel size

Images are stored with y increasing upward (row 0 at the bottom), as the densities of mylattice.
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


CREATEC_HEADER_BYTES = 16384


def read_createc_dat(path):
    """
    Read a Createc .dat image file (format '[Paramet32]': text header of 16384 bytes, then float32 data).

    Returns
    -------
    dict with
        header : dict of the header parameters (key = text after ' / ' when present),
        channels : (n_channels, Num.Y, Num.X) float array, rows in scan order (row 0 = first scan line);
            with forward and backward scans, the forward channels come first,
        size_A : (width, height) nominal scan size in Angstrom from the piezo calibration,
        bias_mV, setpoint_pA : bias and current setpoint.
    """
    with open(path, "rb") as f:
        raw = f.read()
    if not raw.startswith(b"[Paramet32]"):
        raise ValueError(f"{path}: not a Createc '[Paramet32]' .dat file")
    header = {}
    for line in raw[:CREATEC_HEADER_BYTES].split(b"\x00", 1)[0].decode("latin-1").splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.split(" / ", 1)[-1].strip()
        if key:
            header[key] = value.strip()
    nx, ny = int(header["Num.X"]), int(header["Num.Y"])
    data = np.frombuffer(raw[CREATEC_HEADER_BYTES:], dtype="<f4")[1:]  # the first value is not part of the image
    n_ch = len(data) // (nx * ny)
    channels = data[:n_ch * nx * ny].reshape(n_ch, ny, nx).astype(float)
    bits = int(header.get("DAC-Type", "20bit").rstrip("bit"))
    volt_per_dac = 20.0 / 2 ** bits
    dac_x = float(header["Xpiezoconst"]) * float(header.get("GainX", 1)) * volt_per_dac
    dac_y = float(header["YPiezoconst"]) * float(header.get("GainY", 1)) * volt_per_dac
    size = (nx * float(header["Delta X [Dac]"]) * dac_x, ny * float(header["Delta Y [Dac]"]) * dac_y)
    return {"header": header, "channels": channels, "size_A": size,
            "bias_mV": float(header.get("BiasVolt.[mV]", "nan")), "setpoint_pA": float(header.get("FBLogIset", "nan"))}


def read_nanonis_sxm(path):
    """
    Read a Nanonis .sxm image file (text header up to ':SCANIT_END:', then big-endian float32 data).

    Returns
    -------
    dict with
        header : dict of the header entries (key without colons -> list of text lines),
        channels : list of dicts {name, unit, direction ('forward' or 'backward'), data}, with data (ny, nx) and
            rows ordered with y upward (row 0 = bottom of the scan) and backward scans flipped to the forward
            orientation,
        size_A : (width, height) in Angstrom (SCAN_RANGE),
        bias_mV : bias (BIAS, converted to mV), or nan.
    """
    with open(path, "rb") as f:
        raw = f.read()
    end = raw.find(b":SCANIT_END:")
    if end < 0:
        raise ValueError(f"{path}: not a Nanonis .sxm file (no :SCANIT_END:)")
    header = {}
    key = None
    for line in raw[:end].decode("latin-1").splitlines():
        line = line.rstrip()
        if line.startswith(":") and line.endswith(":") and len(line) > 2:
            key = line.strip(":")
            header[key] = []
        elif key is not None and line.strip():
            header[key].append(line.strip())
    start = raw.find(b"\x1a\x04", end)
    if start < 0:
        raise ValueError(f"{path}: data marker \\x1a\\x04 not found")
    nx, ny = (int(v) for v in header["SCAN_PIXELS"][0].split()[:2])
    width, height = (float(v) * 1e10 for v in header["SCAN_RANGE"][0].split()[:2])
    direction_up = header.get("SCAN_DIR", ["up"])[0].strip().lower() == "up"
    rows = [r.split("\t") if "\t" in r else r.split() for r in header["DATA_INFO"]]
    cols = [c.strip().lower() for c in rows[0]]
    data = np.frombuffer(raw[start + 2:], dtype=">f4").astype(float)
    channels, offset = [], 0
    for r in rows[1:]:
        entry = dict(zip(cols, [v.strip() for v in r]))
        both = entry.get("direction", "both").lower() == "both"
        for direction in (("forward", "backward") if both else ("forward",)):
            img = data[offset:offset + nx * ny].reshape(ny, nx)
            offset += nx * ny
            if direction == "backward":
                img = img[:, ::-1]                      # stored in scan order, right to left
            if not direction_up:
                img = img[::-1]                         # first stored line at the top
            channels.append({"name": entry.get("name", "?"), "unit": entry.get("unit", ""), "direction": direction,
                             "data": img.copy()})
    try:
        bias = float(header["BIAS"][0]) * 1e3
    except (KeyError, ValueError, IndexError):
        bias = float("nan")
    return {"header": header, "channels": channels, "size_A": (width, height), "bias_mV": bias}


def read_text_matrix(path):
    """
    Read an image exported as a text matrix (Gwyddion, WSxM, ...): (data, width_A or None).

    Lines starting with '#' are comments; a Gwyddion header line '# Width: 35.000 nm' (or A, pm, um) gives the
    width. Rows are in the order of the file (top row first, as in an image).
    """
    width = None
    # Angstrom per unit (micro: ASCII u, micro sign U+00B5 or Greek mu U+03BC; Angstrom: A, Å or U+212B)
    units = {"m": 1e10, "mm": 1e7, "um": 1e4, "\u00b5m": 1e4, "\u03bcm": 1e4, "nm": 10.0, "pm": 0.01,
             "a": 1.0, "\u00e5": 1.0, "\u212b": 1.0}
    try:
        with open(path, encoding="utf-8") as f:
            head = [line for line in f if line.startswith("#")]
    except UnicodeDecodeError:
        with open(path, encoding="latin-1") as f:
            head = [line for line in f if line.startswith("#")]
    for line in head:
        text = line.lstrip("#").strip()
        if text.lower().startswith("width:"):
            parts = text.split(":", 1)[1].split()
            if parts:
                unit = parts[1].lower() if len(parts) > 1 else "nm"
                if unit not in units:
                    raise ValueError(f"{os.path.basename(path)}: unknown unit {parts[1]!r} in the line {line.strip()!r}; "
                                     f"give the width with --size (Python: size=) in Angstrom")
                try:
                    width = float(parts[0]) * units[unit]
                except ValueError:
                    width = None
    delimiter = "," if path.lower().endswith(".csv") else None
    data = np.loadtxt(path, comments="#", delimiter=delimiter, ndmin=2)
    return data, width


def load_image(path, scan_size=None, scale_bar_length=None, colormap="luminance", origin="upper", crop=None,
               channel=0):
    """
    Load an STM image as an STMImage (y upward).

    Parameters
    ----------
    path : str
        Raw data: Createc .dat, Nanonis .sxm. Arrays: .npy (height map), .npz (data + dx, y upward),
        text matrices (.txt, .asc, .csv; a 3-column .txt is read as mylattice STM_density.txt).
        Rendered images: PNG/JPG/TIF/BMP.
    scan_size : float, optional
        Width of the full image in Angstrom (before cropping); for .dat files it replaces the nominal size of
        the piezo calibration (e.g. a size calibrated with a known lattice).
    scale_bar_length : float, optional
        Length in Angstrom of a burned-in scale bar (rendered images); sets the pixel size.
    colormap : str
        See rgb_to_scalar.
    origin : 'upper' or 'lower'
        Row 0 of the file is the top ('upper', image files) or the bottom of the scan.
    crop : dict, optional
        {'rows': [r0, r1], 'cols': [c0, c1]} in file pixel coordinates (before flipping).
    channel : int or str
        Channel of a raw file: index (Createc .dat: see read_createc_dat; Nanonis .sxm: index in the list of
        read_nanonis_sxm) or, for .sxm, a channel name such as 'Z' or 'Z backward'.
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
                raise ValueError(f"no scale bar found in {os.path.basename(path)}; give the width of the image with "
                                 f"--size (Python: size=) in Angstrom")
            meta["scale_bar"] = bar
            dx = scale_bar_length / bar["length_px"]
        elif scan_size is not None:
            dx = scan_size / data.shape[1]
        else:
            raise ValueError(f"{os.path.basename(path)} is a rendered image: give its width with --size (Python: "
                             f"size=) in Angstrom, or the length of its scale bar with --scale-bar (Python: scale_bar=)")
    elif ext == ".npz":
        with np.load(path) as f:
            data = f["data"]
            dx = float(f["dx"])
        origin = "lower"
    elif ext == ".npy":
        data = np.load(path)
        if scan_size is None:
            raise ValueError(f"{os.path.basename(path)}: give the width of the image with --size (Python: size=) in "
                             f"Angstrom")
        dx = scan_size / data.shape[1]
    elif ext == ".dat":
        dat = read_createc_dat(path)
        data = dat["channels"][channel]
        dx = scan_size / data.shape[1] if scan_size is not None else dat["size_A"][0] / data.shape[1]
        meta.update(channel=int(channel), bias_mV=dat["bias_mV"], setpoint_pA=dat["setpoint_pA"],
                    nominal_size_A=dat["size_A"][0])
    elif ext == ".sxm":
        sxm = read_nanonis_sxm(path)
        chans = sxm["channels"]
        if isinstance(channel, str):
            want = channel.lower().split()
            name, direction = want[0], (want[1] if len(want) > 1 else "forward")
            match = [c for c in chans if c["name"].lower() == name and c["direction"] == direction]
            if not match:
                known = ", ".join(f"{c['name']} {c['direction']}" for c in chans)
                raise ValueError(f"{path}: no channel {channel!r}; available: {known}")
            chan = match[0]
        else:
            chan = chans[channel]
        data = chan["data"]
        dx = scan_size / data.shape[1] if scan_size is not None else sxm["size_A"][0] / data.shape[1]
        meta.update(channel=f"{chan['name']} {chan['direction']}", unit=chan["unit"], bias_mV=sxm["bias_mV"],
                    nominal_size_A=sxm["size_A"][0])
        origin = "lower"                                   # read_nanonis_sxm already orders the rows y upward
    elif ext in (".txt", ".asc", ".csv"):
        table, width = read_text_matrix(path)
        if ext == ".txt" and table.shape[1] == 3:          # mylattice STM_density.txt: x, y, value columns
            n = int(round(np.sqrt(len(table))))
            data = table[:, 2].reshape(n, n)
            dx = table[1, 0] - table[0, 0]
            origin = "lower"
        else:
            data = table
            if scan_size is None and width is None:
                raise ValueError("no '# Width:' line in the file: give the width of the image with --size (Python: "
                                 "size=) in Angstrom")
            dx = (scan_size if scan_size is not None else width) / data.shape[1]
    else:
        raise ValueError(f"unsupported image format {ext!r} (supported: .sxm, .dat, .npy, .npz, .txt, .asc, .csv, "
                         f".png, .jpg, .tif, .bmp; see docs/image_formats.md)")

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
