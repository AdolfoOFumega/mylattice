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
# Createc "Channelselectval" bit -> channel name (the channels of a file follow the bit order)
CREATEC_CHANNELS = ["Topography (Z)", "Current", "ADC1", "ADC2", "ADC3", "ADC4", "ADC5", "ADC6"]


def _raw_bytes(source):
    """Bytes of a file given as a path, a file object or bytes."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        return bytes(source)
    if hasattr(source, "read"):
        return source.read()
    with open(source, "rb") as f:
        return f.read()


def _source_name(source, filename=None):
    if filename:
        return str(filename)
    if isinstance(source, (str, os.PathLike)):
        return os.fspath(source)
    return getattr(source, "name", "data")


def read_createc_dat(source):
    """
    Read a Createc .dat image file: versions '[Parameter]' (int16), '[Paramet32]' (float32) and '[Paramco32]'
    (zlib-compressed float32), all with a 16384-byte text header.

    Parameters
    ----------
    source : path, file object or bytes

    Returns
    -------
    dict with
        header : dict of the header parameters (key = text after ' / ' when present),
        channels : (n_channels, Num.Y, Num.X) float array, rows in scan order (row 0 = first scan line);
            with forward and backward scans, the forward channels come first,
        names : name of every channel (from Channelselectval: 'Topography (Z)', 'Current', 'ADC1', ...),
        size_A : (width, height) nominal scan size in Angstrom from the piezo calibration,
        z_per_dac_A : Angstrom per DAC unit of the topography channel (ZPiezoconst x GainZ x 20 V / 2^bits),
        rotation_deg : scan rotation of the instrument (header 'Rotation'),
        bias_mV, setpoint_pA : bias and current setpoint, version : 1, 2 or 3.
    """
    import zlib
    name = _source_name(source)
    raw = _raw_bytes(source)
    if raw.startswith(b"[Paramco32]"):
        version = 3
    elif raw.startswith(b"[Paramet32]"):
        version = 2
    elif raw.startswith(b"[Parameter]"):
        version = 1
    else:
        raise ValueError(f"{os.path.basename(name)}: not a Createc .dat file (first line {raw[:12]!r}; expected "
                         f"[Paramet32], [Paramco32] or [Parameter])")
    header = {}
    for line in raw[:CREATEC_HEADER_BYTES].split(b"\x00", 1)[0].decode("latin-1").splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.split(" / ", 1)[-1].strip()
        if key:
            header[key] = value.strip()
    nx, ny = int(header["Num.X"]), int(header["Num.Y"])
    body = raw[CREATEC_HEADER_BYTES:]
    if version == 3:
        body = zlib.decompress(body)[4:]                    # a leading 4-byte buffer
        data = np.frombuffer(body[:len(body) // 4 * 4], dtype="<f4")
    elif version == 2:
        data = np.frombuffer(body[:len(body) // 4 * 4], dtype="<f4")[1:]   # the first value is not part of the image
    else:
        data = np.frombuffer(body[2:2 + (len(body) - 2) // 2 * 2], dtype="<i2")
    n_header = int(float(header.get("Channels", 0) or 0))
    n_ch = len(data) // (nx * ny)
    if 0 < n_header <= n_ch:
        n_ch = n_header if n_ch < 2 * n_header else 2 * n_header
    if n_ch < 1:
        raise ValueError(f"{os.path.basename(name)}: not enough data for one {nx} x {ny} image")
    channels = data[:n_ch * nx * ny].reshape(n_ch, ny, nx).astype(float)
    bits = int(str(header.get("DAC-Type", "20bit")).rstrip("bit") or 20)
    volt_per_dac = 20.0 / 2 ** bits
    dac_x = float(header["Xpiezoconst"]) * float(header.get("GainX", 1)) * volt_per_dac
    dac_y = float(header.get("YPiezoconst", header["Xpiezoconst"])) * float(header.get("GainY", 1)) * volt_per_dac
    size = (nx * float(header["Delta X [Dac]"]) * dac_x, ny * float(header.get("Delta Y [Dac]",
                                                                                header["Delta X [Dac]"])) * dac_y)
    try:                                                    # the scan size written by the instrument, if present
        size = (float(header["Length x[A]"]), float(header.get("Length y[A]", header["Length x[A]"])))
    except (KeyError, ValueError):
        pass
    try:
        z_per_dac = float(header["ZPiezoconst"]) * float(header.get("GainZ", 1)) * volt_per_dac
    except (KeyError, ValueError):
        z_per_dac = None
    try:
        select = int(float(header.get("Channelselectval", 1)))
    except ValueError:
        select = 1
    selected = [CREATEC_CHANNELS[b] if b < len(CREATEC_CHANNELS) else f"Channel {b}"
                for b in range(16) if select >> b & 1] or ["Topography (Z)"]
    names = []
    for i in range(n_ch):
        base = selected[i % len(selected)] if i < 2 * len(selected) else f"Channel {i}"
        direction = " backward" if (n_ch == 2 * len(selected) and i >= len(selected)) else ""
        names.append(base + direction)
    try:
        rotation = float(header.get("Rotation", "0") or 0)
    except ValueError:
        rotation = 0.0
    return {"header": header, "channels": channels, "names": names, "size_A": size, "z_per_dac_A": z_per_dac,
            "rotation_deg": rotation, "version": version,
            "bias_mV": float(header.get("BiasVolt.[mV]", header.get("Biasvolt[mV]", "nan"))),
            "setpoint_pA": float(header.get("FBLogIset", "nan"))}


def _nanonis_setpoint_pA(header):
    """Current setpoint (pA) from the Z-CONTROLLER section of a Nanonis header, or nan."""
    lines = header.get("Z-CONTROLLER", [])
    if len(lines) < 2:
        return float("nan")
    names = [c.strip().lower() for c in lines[0].split("\t")]
    values = [v.strip() for v in lines[1].split("\t")]
    for n, v in zip(names, values):
        if n == "setpoint":
            parts = v.split()
            try:
                value = float(parts[0])
            except (ValueError, IndexError):
                return float("nan")
            unit = parts[1] if len(parts) > 1 else "A"
            return value * {"A": 1e12, "nA": 1e3, "pA": 1.0}.get(unit, 1e12)
    return float("nan")


def read_nanonis_sxm(source):
    """
    Read a Nanonis .sxm image file (text header up to ':SCANIT_END:', then big-endian float32 data).

    Parameters
    ----------
    source : path, file object or bytes

    Returns
    -------
    dict with
        header : dict of the header entries (key without colons -> list of text lines),
        channels : list of dicts {name, unit, direction ('forward' or 'backward'), data}, with data (ny, nx) and
            rows ordered with y upward (row 0 = bottom of the scan) and backward scans flipped to the forward
            orientation,
        size_A : (width, height) in Angstrom (SCAN_RANGE),
        rotation_deg : scan angle of the instrument (SCAN_ANGLE),
        bias_mV : bias (BIAS, converted to mV), or nan; setpoint_pA : current setpoint, or nan.
    """
    name = _source_name(source)
    raw = _raw_bytes(source)
    end = raw.find(b":SCANIT_END:")
    if end < 0:
        raise ValueError(f"{os.path.basename(name)}: not a Nanonis .sxm file (no :SCANIT_END:)")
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
        raise ValueError(f"{os.path.basename(name)}: data marker \\x1a\\x04 not found")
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
            if offset + nx * ny > len(data):
                break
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
    try:
        rotation = float(header.get("SCAN_ANGLE", ["0"])[0])
    except (ValueError, IndexError):
        rotation = 0.0
    return {"header": header, "channels": channels, "size_A": (width, height), "bias_mV": bias,
            "setpoint_pA": _nanonis_setpoint_pA(header), "rotation_deg": rotation}


TEXT_UNITS = {"m": 1e10, "mm": 1e7, "um": 1e4, "µm": 1e4, "μm": 1e4, "nm": 10.0, "pm": 0.01,
              "a": 1.0, "å": 1.0, "Å": 1.0}


def read_text_matrix(source, filename=None):
    """
    Read an image exported as a text matrix (Gwyddion, WSxM, ...): (data, width_A or None).

    Lines starting with '#' are comments; a Gwyddion header line '# Width: 35.000 nm' (or A, pm, um) gives the
    width. Rows are in the order of the file (top row first, as in an image). `source` is a path, a file object or
    bytes (then give `filename` for the extension).
    """
    import io as _io
    name = _source_name(source, filename)
    raw = _raw_bytes(source)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    width = None
    # Angstrom per unit (micro: ASCII u, micro sign U+00B5 or Greek mu U+03BC; Angstrom: A, Å or U+212B)
    for line in text.splitlines():
        if not line.startswith("#"):
            continue
        entry = line.lstrip("#").strip()
        if entry.lower().startswith("width:"):
            parts = entry.split(":", 1)[1].split()
            if parts:
                unit = parts[1].lower() if len(parts) > 1 else "nm"
                if unit not in TEXT_UNITS:
                    raise ValueError(f"{os.path.basename(name)}: unknown unit {parts[1]!r} in the line {line.strip()!r}; "
                                     f"give the width with --size (Python: size=) in Angstrom")
                try:
                    width = float(parts[0]) * TEXT_UNITS[unit]
                except ValueError:
                    width = None
    delimiter = "," if name.lower().endswith(".csv") else None
    data = np.loadtxt(_io.StringIO(text), comments="#", delimiter=delimiter, ndmin=2)
    return data, width


SCAN_EXTENSIONS = (".sxm", ".dat", ".npy", ".npz", ".txt", ".asc", ".csv") + IMAGE_EXTENSIONS


class ScanFile:
    """
    An STM file parsed once (see open_scan): its channels, scan size and metadata.

    Attributes
    ----------
    name : file name; kind : 'createc', 'nanonis', 'npz', 'npy', 'text', 'density' or 'image'
    channels : list of dicts {index, name, unit, direction, label}
    size_A : width of the scan in Angstrom stored in the file, or None (then scan_size must be given)
    meta : metadata (bias_mV, setpoint_pA, scan_rotation_deg, ...)
    """

    def __init__(self, name, kind, arrays, channels, size_A=None, meta=None, fixed_origin=None, dx=None, rgb=None):
        self.name = name
        self.kind = kind
        self._arrays = arrays
        self.channels = channels
        self.size_A = size_A
        self.meta = meta or {}
        self.fixed_origin = fixed_origin
        self._dx = dx
        self._rgb = rgb

    @property
    def labels(self):
        """Readable channel names, e.g. 'Z forward', 'Topography (Z)'."""
        return [c["label"] for c in self.channels]

    @property
    def shape(self):
        return self._arrays[0].shape[:2] if self._rgb is None else self._rgb.shape[:2]

    @property
    def has_size(self):
        """True when the file itself gives the scan size (raw files, .npz, text with a width line)."""
        return self.size_A is not None or self._dx is not None

    def channel_index(self, channel):
        """Index of a channel given by index, label ('Z forward') or name ('Z' = forward)."""
        if isinstance(channel, (int, np.integer)):
            if not -len(self.channels) <= channel < len(self.channels):
                raise ValueError(f"{self.name}: channel {channel} does not exist ({len(self.channels)} channels)")
            return int(channel) % len(self.channels)
        want = str(channel).strip().lower()
        for c in self.channels:
            if want in (c["label"].lower(), f"{c['name']} {c['direction']}".lower()):
                return c["index"]
        for c in self.channels:
            if want == c["name"].lower() and c["direction"] in ("forward", ""):
                return c["index"]
        raise ValueError(f"{self.name}: no channel {channel!r}; available: {', '.join(self.labels)}")

    def image(self, channel=0, scan_size=None, scale_bar_length=None, colormap="luminance", origin=None, crop=None,
              physical_units=False):
        """
        The channel as an STMImage (y upward).

        scan_size (Angstrom) replaces the size stored in the file; origin ('upper' or 'lower') says whether row 0 of
        the file is the top of the image (default 'upper' when the format does not fix it); crop =
        {'rows': [r0, r1], 'cols': [c0, c1]} in file pixels; physical_units=True converts heights to Angstrom
        (Createc topography in DAC units, Nanonis heights in m) instead of keeping the units of the file.
        """
        meta = dict(self.meta)
        if self.kind == "image":
            data = rgb_to_scalar(self._rgb, colormap)
            meta["colormap"] = colormap
            if scale_bar_length is not None:
                bar = detect_scale_bar(self._rgb)
                if bar is None:
                    raise ValueError(f"no scale bar found in {os.path.basename(self.name)}; give the width of the "
                                     f"image with --size (Python: size=) in Angstrom")
                meta["scale_bar"] = bar
                dx = scale_bar_length / bar["length_px"]
                meta["size_source"] = "scale bar"
            elif scan_size is not None:
                dx = scan_size / data.shape[1]
                meta["size_source"] = "given"
            else:
                raise ValueError(f"{os.path.basename(self.name)} is a rendered image: give its width with --size "
                                 f"(Python: size=) in Angstrom, or the length of its scale bar with --scale-bar "
                                 f"(Python: scale_bar=)")
        else:
            index = self.channel_index(channel)
            info = self.channels[index]
            data = self._arrays[index]
            if scan_size is not None:
                dx = scan_size / data.shape[1]
                meta["size_source"] = "given"
            elif self._dx is not None:
                dx = self._dx
                meta["size_source"] = "file"
            elif self.size_A is not None:
                dx = self.size_A / data.shape[1]
                meta["size_source"] = "file"
            else:
                raise ValueError(f"{os.path.basename(self.name)}: give the width of the image with --size (Python: "
                                 f"size=) in Angstrom")
            meta["channel"] = info["label"] if self.kind == "nanonis" else (
                int(channel) if isinstance(channel, (int, np.integer)) else index)
            meta["channel_label"] = info["label"]
            if info.get("unit"):
                meta["unit"] = info["unit"]
            if physical_units and info.get("scale"):
                data = data * info["scale"]
                meta["unit"] = info["physical_unit"]
        if crop:
            r0, r1 = crop.get("rows", [0, data.shape[0]])
            c0, c1 = crop.get("cols", [0, data.shape[1]])
            data = data[r0:r1, c0:c1]
            meta["crop"] = {"rows": [r0, r1], "cols": [c0, c1]}
        origin = self.fixed_origin or origin or "upper"
        if origin == "upper":
            data = data[::-1]
        meta["origin"] = origin
        return STMImage(np.array(data, dtype=float), dx, meta)


def open_scan(source, filename=None):
    """
    Open an STM file once and list its channels (ScanFile).

    Parameters
    ----------
    source : path, file object or bytes (e.g. an upload in the GUI)
    filename : name of the file when source is bytes (its extension selects the format)

    Supported formats: Createc .dat, Nanonis .sxm, .npy, .npz (data + dx), text matrices (.txt, .asc, .csv;
    Gwyddion '# Width:' header; a 3-column .txt is a mylattice STM_density.txt) and rendered images
    (PNG/JPG/TIF/BMP, colormap inverted when the image is requested).
    """
    import io as _io
    name = _source_name(source, filename)
    ext = os.path.splitext(name)[1].lower()
    meta = {"path": os.path.abspath(name) if isinstance(source, (str, os.PathLike)) else name}
    if ext in IMAGE_EXTENSIONS:
        from PIL import Image
        with Image.open(_io.BytesIO(_raw_bytes(source))) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=float) / 255.0
        return ScanFile(name, "image", [], [{"index": 0, "name": "image", "unit": "", "direction": "",
                                              "label": "image (colormap inverted)"}], meta=meta, rgb=rgb)
    if ext == ".npz":
        with np.load(_io.BytesIO(_raw_bytes(source))) as f:
            data = np.asarray(f["data"], dtype=float)
            dx = float(f["dx"])
        return ScanFile(name, "npz", [data], [{"index": 0, "name": "data", "unit": "", "direction": "",
                                               "label": "data"}], meta=meta, fixed_origin="lower", dx=dx)
    if ext == ".npy":
        data = np.load(_io.BytesIO(_raw_bytes(source)))
        return ScanFile(name, "npy", [np.asarray(data, dtype=float)],
                        [{"index": 0, "name": "data", "unit": "", "direction": "", "label": "data"}], meta=meta)
    if ext == ".dat":
        dat = read_createc_dat(source)
        arrays, channels = [], []
        for i, label in enumerate(dat["names"]):
            arrays.append(dat["channels"][i])
            direction = "backward" if label.endswith(" backward") else "forward"
            entry = {"index": i, "name": label.replace(" backward", ""), "unit": "DAC", "direction": direction,
                     "label": label}
            if label.startswith("Topography") and dat["z_per_dac_A"]:
                entry.update(scale=dat["z_per_dac_A"], physical_unit="A")
            channels.append(entry)
        meta.update(bias_mV=dat["bias_mV"], setpoint_pA=dat["setpoint_pA"], nominal_size_A=dat["size_A"][0],
                    scan_rotation_deg=dat["rotation_deg"], format=f"Createc v{dat['version']}")
        return ScanFile(name, "createc", arrays, channels, size_A=dat["size_A"][0], meta=meta)
    if ext == ".sxm":
        sxm = read_nanonis_sxm(source)
        arrays, channels = [], []
        for i, c in enumerate(sxm["channels"]):
            arrays.append(c["data"])
            entry = {"index": i, "name": c["name"], "unit": c["unit"], "direction": c["direction"],
                     "label": f"{c['name']} {c['direction']}"}
            if c["unit"] == "m":                            # heights: Angstrom on request
                entry.update(scale=1e10, physical_unit="A")
            channels.append(entry)
        meta.update(bias_mV=sxm["bias_mV"], setpoint_pA=sxm["setpoint_pA"], nominal_size_A=sxm["size_A"][0],
                    scan_rotation_deg=sxm["rotation_deg"], format="Nanonis")
        return ScanFile(name, "nanonis", arrays, channels, size_A=sxm["size_A"][0], meta=meta, fixed_origin="lower")
    if ext in (".txt", ".asc", ".csv"):
        table, width = read_text_matrix(source, filename=name)
        if ext == ".txt" and table.shape[1] == 3:          # mylattice STM_density.txt: x, y, value columns
            n = int(round(np.sqrt(len(table))))
            data = table[:, 2].reshape(n, n)
            return ScanFile(name, "density", [data], [{"index": 0, "name": "density", "unit": "", "direction": "",
                                                        "label": "density"}],
                            meta=meta, fixed_origin="lower", dx=float(table[1, 0] - table[0, 0]))
        return ScanFile(name, "text", [table], [{"index": 0, "name": "data", "unit": "", "direction": "",
                                                 "label": "data"}], size_A=width, meta=meta)
    raise ValueError(f"unsupported image format {ext!r} (supported: .sxm, .dat, .npy, .npz, .txt, .asc, .csv, "
                     f".png, .jpg, .tif, .bmp; see docs/image_formats.md)")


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
        Width of the full image in Angstrom (before cropping); for .dat/.sxm files it replaces the size stored in
        the file (e.g. a size calibrated with a known lattice).
    scale_bar_length : float, optional
        Length in Angstrom of a burned-in scale bar (rendered images); sets the pixel size.
    colormap : str
        See rgb_to_scalar.
    origin : 'upper' or 'lower'
        Row 0 of the file is the top ('upper', image files) or the bottom of the scan.
    crop : dict, optional
        {'rows': [r0, r1], 'cols': [c0, c1]} in file pixel coordinates (before flipping).
    channel : int or str
        Channel of a raw file: index or name, e.g. 'Z' or 'Z backward' (Nanonis), 'Topography (Z)' or 'Current'
        (Createc); see open_scan(path).labels.
    """
    return open_scan(path).image(channel, scan_size=scan_size, scale_bar_length=scale_bar_length,
                                 colormap=colormap, origin=origin, crop=crop)


def crop_region(image, center=None, size=None):
    """
    Square region of an STMImage, cut at whole pixels (nothing is resampled).

    center : (x, y) in Angstrom from the centre of the image (x to the right, y up); default: the centre
    size : side in Angstrom; default: the shorter side of the image
    A region that would leave the image raises a ValueError.
    """
    H, W = image.shape
    n = min(H, W) if size is None else int(round(float(size) / image.dx))
    if not 1 <= n <= min(H, W):
        raise ValueError(f"a region of {float(size):.1f} A does not fit in the image ({image})")
    cx, cy = (0.0, 0.0) if center is None else (float(center[0]), float(center[1]))
    x0 = int(round(0.5 * (W - n) + cx / image.dx))
    y0 = int(round(0.5 * (H - n) + cy / image.dx))
    if x0 < -1 or y0 < -1 or x0 + n > W + 1 or y0 + n > H + 1:
        raise ValueError(f"the region of {n * image.dx:.1f} A around ({cx:.1f}, {cy:.1f}) A leaves the image ({image})")
    x0, y0 = min(max(x0, 0), W - n), min(max(y0, 0), H - n)          # rounding at the edges
    return STMImage(image.data[y0:y0 + n, x0:x0 + n], image.dx, dict(image.meta))


def to_grid(image, grid, center=None):
    """
    Resample part of an STMImage onto a Grid (antialiased cubic interpolation).

    center : (x, y) in Angstrom from the centre of the image (x to the right, y up) of the region to take; the
    default is the central region. The grid must fit inside the image. Returns an (n, n) array.
    """
    H, W = image.shape
    factor = grid.dx / image.dx
    data = image.data
    if factor > 1:
        data = ndimage.gaussian_filter(data, sigma=0.5 * np.sqrt(factor ** 2 - 1))
    cx, cy = (0.0, 0.0) if center is None else (float(center[0]), float(center[1]))
    coords = (np.arange(grid.n) - 0.5 * (grid.n - 1)) * grid.dx / image.dx
    u = coords + 0.5 * (W - 1) + cx / image.dx
    v = coords + 0.5 * (H - 1) + cy / image.dx
    if u.min() < -0.5 or u.max() > W - 0.5 or v.min() < -0.5 or v.max() > H - 0.5:
        if center is None:
            raise ValueError(f"the network needs a field of view of {grid.size:.1f} A ({grid}), but the image is only "
                             f"{min(image.size):.1f} A wide ({image})")
        raise ValueError(f"the region of {grid.size:.1f} A around ({cx:.1f}, {cy:.1f}) A leaves the image ({image})")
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
