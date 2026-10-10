"""Preprocessing shared by synthetic and experimental images, and the network inputs.

Every image (synthetic or measured) goes through the same steps, so that the network
sees identical statistics:

1. level: robust plane (or quadratic) background and per-scan-line median subtraction
2. standardize: (img - median) / (1.4826 MAD), clipped
3. real-space channel: the standardized image (B, 1, n, n)
4. FFT channel: windowed, zero-padded half-plane log|F|, normalized, low |k| zeroed,
   cropped to |kx|, |ky| <= kmax, plus CoordConv channels kx/kmax, ky/kmax, |k|/kmax
"""
import math

import numpy as np
import torch

from ..windows_fft import circular_window, hex_window


def _design(n, order, dtype, device):
    t = torch.linspace(-1.0, 1.0, n, dtype=dtype, device=device)
    Y, X = torch.meshgrid(t, t, indexing="ij")
    cols = [torch.ones_like(X), X, Y]
    if order >= 2:
        cols += [X * X, X * Y, Y * Y]
    return torch.stack([c.reshape(-1) for c in cols], dim=1)        # (n*n, P)


def level(img, plane_order=1, line_level="median", fast_axis="x"):
    """
    Remove a plane (order 1) or quadratic (order 2) background, then level every scan line.

    img : (B, n, n) tensor, rows are y, columns x; with fast_axis 'x' each row is a scan line.
    """
    B, H, W = img.shape
    if plane_order:
        design = _design(H, plane_order, img.dtype, img.device)
        flat = img.reshape(B, -1)
        coef = torch.linalg.lstsq(design, flat.T).solution            # (P, B)
        img = img - (design @ coef).T.reshape(B, H, W)
    if line_level:
        dim = 2 if fast_axis == "x" else 1
        if line_level == "median":
            img = img - img.median(dim=dim, keepdim=True).values
        elif line_level == "mean":
            img = img - img.mean(dim=dim, keepdim=True)
        else:
            raise ValueError(f"Unknown line_level {line_level!r}")
    return img


def standardize(img, clip=5.0):
    """Robust standardization (median / MAD) per image, clipped to +-clip."""
    flat = img.reshape(img.shape[0], -1)
    median = flat.median(dim=1).values
    mad = (flat - median[:, None]).abs().median(dim=1).values
    scale = (1.4826 * mad).clamp_min(1e-12)
    out = (img - median[:, None, None]) / scale[:, None, None]
    return out.clamp(-clip, clip) if clip else out


class FFTFeatures:
    """
    Network input built from the FFT of standardized images (see module docstring).

    Parameters
    ----------
    grid : Grid
    window : 'circular', 'hexagonal' or None
    alpha : taper fraction of the window
    pad : zero-padding factor of the FFT
    kmin, kmax : 1/Angstrom; |k| < kmin is zeroed, the map is cropped to |kx|, |ky| <= kmax
    """

    def __init__(self, grid, window="circular", alpha=0.3, pad=2, kmin=0.10, kmax=4.5, device=None):
        n = grid.n
        self.n = n
        self.npad = int(pad * n)
        if window == "circular":
            w = circular_window((n, n), alpha=alpha)
        elif window == "hexagonal":
            w = hex_window((n, n), alpha=alpha, orientation="flat")
        elif window is None:
            w = np.ones((n, n))
        else:
            raise ValueError(f"Unknown window {window!r}")
        w = w / np.sqrt(np.mean(w ** 2))
        self.window = torch.tensor(w, dtype=torch.float32, device=device)

        ky = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(self.npad, d=grid.dx))
        kx = 2 * np.pi * np.fft.rfftfreq(self.npad, d=grid.dx)
        kmax = min(kmax, np.pi / grid.dx)
        self.rows = np.flatnonzero(np.abs(ky) <= kmax)
        self.cols = np.flatnonzero(kx <= kmax)
        self.kx = kx[self.cols]
        self.ky = ky[self.rows]
        KX, KY = np.meshgrid(self.kx, self.ky)
        K = np.hypot(KX, KY)
        self.low = torch.tensor(K < kmin, device=device)
        coords = np.stack([KX / kmax, KY / kmax, K / kmax]).astype(np.float32)
        self.coords = torch.tensor(coords, device=device)
        self.kmax = kmax

    @property
    def shape(self):
        return (4, len(self.rows), len(self.cols))

    def to(self, device):
        self.window = self.window.to(device)
        self.low = self.low.to(device)
        self.coords = self.coords.to(device)
        return self

    def magnitude(self, img):
        """|F| of the windowed image on the cropped half plane (B, Hk, Wk)."""
        F = torch.fft.rfft2(img.float() * self.window, s=(self.npad, self.npad))
        F = torch.fft.fftshift(F, dim=-2)
        rows = torch.as_tensor(self.rows, device=img.device)
        cols = torch.as_tensor(self.cols, device=img.device)
        return F.abs().index_select(-2, rows).index_select(-1, cols)

    def __call__(self, img):
        mag = self.magnitude(img)
        flat = mag.flatten(1)
        floor = 1e-3 * flat.median(dim=1).values
        logmag = torch.log(mag + floor[:, None, None])
        logmag = standardize(logmag, clip=8.0)
        logmag = logmag.masked_fill(self.low, 0.0)
        coords = self.coords.expand(img.shape[0], -1, -1, -1)
        return torch.cat([logmag[:, None], coords], dim=1)


class Preprocessor:
    """Leveling + standardization + FFT features, configured from the `image` section."""

    def __init__(self, image_spec, grid, device=None):
        pre = image_spec["preprocess"]
        fft = image_spec["fft"]
        self.plane_order = int(pre.get("plane_order", 1))
        self.line_level = pre.get("line_level", "median")
        self.clip = float(pre.get("clip_sigma", 5.0))
        self.fast_axis = image_spec.get("fast_axis", "x")
        self.fft = FFTFeatures(grid, window=fft.get("window", "circular"), alpha=float(fft.get("alpha", 0.3)),
                               pad=int(fft.get("pad", 2)), kmin=float(fft.get("kmin", 0.1)),
                               kmax=float(fft.get("kmax", 4.5)), device=device)

    def to(self, device):
        self.fft.to(device)
        return self

    def real(self, img):
        img = level(img.float(), self.plane_order, self.line_level, self.fast_axis)
        return standardize(img, self.clip)

    def __call__(self, img):
        """Network inputs (real (B, 1, n, n), fft (B, 4, Hk, Wk)) from raw images (B, n, n)."""
        real = self.real(img)
        return real[:, None], self.fft(real)


def full_plane(half, kx):
    """
    Full k-plane (for plots) from a half-plane map of a real image: |F(-k)| = |F(k)|.

    half : (n_ky, n_kx) map with kx >= 0 (columns) and ky symmetric (rows), as made by FFTFeatures.
    Returns (full map (n_ky, 2 n_kx - 1), kx_full).
    """
    half = np.asarray(half)
    kx = np.asarray(kx)
    return np.concatenate([half[::-1, :0:-1], half], axis=1), np.concatenate([-kx[:0:-1], kx])
