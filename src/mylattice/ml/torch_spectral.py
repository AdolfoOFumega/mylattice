"""Batched, differentiable synthesis of mylattice densities in torch.

Evaluates the HarmonicStructure of mylattice.spectral for a batch of parameter sets:

    q[b, k]  = sum_l N_kl1 b1_l[b] + N_kl2 b2_l[b]                (true wavevectors)
    c[b, k]  = (w[b] @ K)_k * exp(-2 pi i sum_l N_kl . f_l[b]) * D(|q|) * T_band(q_app)
    img[b]   = c0 + 2 Re sum_k c[b, k] exp(i q_app[b, k] . r)     (Hermitian half of the keys)

with w[b, t] = (s_n or c_n) prod_l (A_l / 2)^m_l. An affine drift r_sample = M r_image
maps the true wavevectors to apparent ones, q_app = M^T q; the vacuum decay acts on
the true |q|. The synthesis is exact on the grid (aliasing included) and is one
batched real matrix product per batch.
"""
import math

import numpy as np
import torch

from .geometry import lattice_reciprocal


class Grid:
    """Square image grid with centred coordinates x_j = (j - (n - 1)/2) dx (Angstrom)."""

    def __init__(self, n, dx):
        self.n = int(n)
        self.dx = float(dx)

    @classmethod
    def from_mylattice(cls, grid_size, scan_area):
        """Grid of MultiLattice.get_density: linspace(-L/2, L/2, N), so dx = L / (N - 1)."""
        return cls(grid_size, scan_area / (grid_size - 1))

    @property
    def size(self):
        """Side of the image in Angstrom (n * dx, as for a measured scan)."""
        return self.n * self.dx

    @property
    def nyquist(self):
        return math.pi / self.dx

    def coords(self, dtype=torch.float64, device=None):
        return (torch.arange(self.n, dtype=dtype, device=device) - 0.5 * (self.n - 1)) * self.dx

    def __repr__(self):
        return f"Grid(n={self.n}, dx={self.dx:.6g})"


def vacuum_decay(q_abs, z, kappa):
    """Tersoff-Hamann factor exp(-z q^2 / (sqrt(4 kappa^2 + q^2) + 2 kappa)), z broadcast over q."""
    q2 = q_abs * q_abs
    return torch.exp(-z[:, None] * q2 / (torch.sqrt(4.0 * kappa * kappa + q2) + 2.0 * kappa))


def band_taper(u, start, stop):
    """1 for u <= start, cos^2 ramp to 0 at u = stop (u = |q| / q_Nyquist)."""
    t = torch.clamp((u - start) / (stop - start), 0.0, 1.0)
    return torch.cos(0.5 * math.pi * t) ** 2


class TorchSpectrum(torch.nn.Module):
    """
    Batched forward model built from a parameter-independent HarmonicStructure.

    Parameters
    ----------
    structure : mylattice.spectral.HarmonicStructure
        Must be Hermitian (true for every Lattice2D type).
    lattice_types : list of str
        Lattice2D type of every lattice (fixes the conventions of a1, a2).
    kappa : float
        Wavefunction decay constant (1/Angstrom) of the vacuum decay.
    cross_weights : str
        'uniform' (Eq. 7) or 'multinomial' (cross products also weighted by n! / prod m_l!, see
        HarmonicStructure.multinomial; the exponential coefficient law).
    """

    def __init__(self, structure, lattice_types, kappa=1.087, cross_weights="uniform"):
        super().__init__()
        if not structure.hermitian:
            raise ValueError("TorchSpectrum needs a Hermitian harmonic structure")
        self.n_lattices = structure.n_lattices
        self.order = structure.max_order
        self.lattice_types = list(lattice_types)
        self.kappa = float(kappa)
        self.fingerprint = structure.fingerprint() + ("" if cross_weights == "uniform" else f"-{cross_weights}")
        self.cross_weights = cross_weights

        half = np.flatnonzero(structure.half)
        dc = np.flatnonzero(structure.is_dc)
        dense = structure.to_dense()
        L, N = self.n_lattices, self.order
        self.register_buffer("keys", torch.tensor(structure.keys[half].reshape(-1, L, 2), dtype=torch.float64))
        self.register_buffer("const_re", torch.tensor(dense[:, half].real, dtype=torch.float64))
        self.register_buffer("const_im", torch.tensor(dense[:, half].imag, dtype=torch.float64))
        self.register_buffer("const_dc", torch.tensor(dense[:, dc].real.sum(axis=1), dtype=torch.float64))
        self.register_buffer("exponents", torch.tensor(structure.tuples, dtype=torch.float64))
        # coefficient of every tuple in cat([s_1..s_N, c_1..c_N])
        order = structure.tuple_order
        self_like = structure.tuple_is_self | (order == 1)
        self.register_buffer("factor_index", torch.tensor(np.where(self_like, order - 1, N + order - 1),
                                                          dtype=torch.long))
        weight = structure.multinomial() if cross_weights == "multinomial" else np.ones(structure.n_tuples)
        if cross_weights not in ("uniform", "multinomial"):
            raise ValueError(f"cross_weights must be 'uniform' or 'multinomial', not {cross_weights!r}")
        self.register_buffer("tuple_weight", torch.tensor(weight, dtype=torch.float64))
        self.key_min_order = structure.key_min_order[half]
        self.key_lattice_mask = structure.key_lattice_mask[half]

    @property
    def n_keys(self):
        return self.keys.shape[0]

    def reciprocal(self, a, b, alpha):
        """Reciprocal bases (B, L, 2, 2) from per-lattice a, b, alpha tensors of shape (B, L)."""
        recip = [lattice_reciprocal(t, a[:, l], b[:, l], alpha[:, l]) for l, t in enumerate(self.lattice_types)]
        return torch.stack(recip, dim=1)

    def wavevectors(self, recip):
        """True wavevectors q (B, K, 2) of the Hermitian half of the keys."""
        return torch.einsum("klj,bljd->bkd", self.keys.to(recip.dtype), recip)

    def coefficients(self, amps, s, c, frac=None):
        """
        Bare coefficients of the Hermitian half (B, K) as (real, imag) and the DC term (B,).

        amps : (B, L) amplitudes A_l; s, c : (B, N) self/cross factors (s[:, 0] = s_1);
        frac : (B, L, 2) translations in fractional coordinates.
        """
        dtype = self.const_re.dtype
        amps, s, c = amps.to(dtype), s.to(dtype), c.to(dtype)
        amp_product = torch.prod((0.5 * amps)[:, None, :] ** self.exponents[None, :, :], dim=-1)   # (B, T)
        factors = torch.cat([s, c], dim=1)[:, self.factor_index] * self.tuple_weight.to(dtype)   # (B, T)
        w = factors * amp_product
        c_re = w @ self.const_re
        c_im = w @ self.const_im
        c0 = w @ self.const_dc
        if frac is not None:
            phase = -2.0 * math.pi * torch.einsum("klj,blj->bk", self.keys, frac.to(dtype))
            cos, sin = torch.cos(phase), torch.sin(phase)
            c_re, c_im = c_re * cos - c_im * sin, c_re * sin + c_im * cos
        return c_re, c_im, c0

    def forward(self, params, grid, bandlimit=None, normalize="standard", out_dtype=torch.float32):
        """
        Images (B, n, n) for a batch of parameters.

        Parameters
        ----------
        params : dict of tensors
            recip (B, L, 2, 2), amps (B, L), s (B, N), c (B, N), and optionally
            frac (B, L, 2), z (B,), sigma (B,) (Gaussian blur, Angstrom), warp (B, 2, 2).
        grid : Grid
        bandlimit : (start, stop) or None
            Taper the apparent wavevectors between start and stop times the Nyquist
            frequency (each axis), as for a band-limited (resampled) image.
        normalize : 'standard' (zero mean, unit std), 'minmax' ([0, 1]) or None.
        out_dtype : torch dtype of the trigonometric tables and of the synthesis.
        """
        recip = params["recip"].to(torch.float64)
        q = self.wavevectors(recip)
        c_re, c_im, c0 = self.coefficients(params["amps"], params["s"], params["c"], params.get("frac"))

        damping = torch.ones_like(c_re)
        # clamped: commensurate ties can give cross terms at exactly q = 0 (non-zero keys), where d|q|/dq is 0/0
        q_abs = torch.sqrt((q * q).sum(-1).clamp_min(1e-30))
        if params.get("z") is not None:
            damping = damping * vacuum_decay(q_abs, params["z"].to(torch.float64), self.kappa)
        if params.get("sigma") is not None:
            sigma = params["sigma"].to(torch.float64)
            damping = damping * torch.exp(-0.5 * (sigma[:, None] * q_abs) ** 2)

        q_app = q
        if params.get("warp") is not None:
            q_app = torch.einsum("bkd,bde->bke", q, params["warp"].to(torch.float64))
        if bandlimit is not None:
            start, stop = bandlimit
            damping = damping * band_taper(q_app[..., 0].abs() / grid.nyquist, start, stop) \
                              * band_taper(q_app[..., 1].abs() / grid.nyquist, start, stop)
        c_re = c_re * damping
        c_im = c_im * damping

        img = synthesize(c_re, c_im, c0, q_app, grid, out_dtype=out_dtype)
        if normalize == "standard":
            img = img - img.mean(dim=(1, 2), keepdim=True)
            img = img / img.std(dim=(1, 2), keepdim=True).clamp_min(1e-12)
        elif normalize == "minmax":
            low = img.amin(dim=(1, 2), keepdim=True)
            img = (img - low) / (img.amax(dim=(1, 2), keepdim=True) - low).clamp_min(1e-12)
        return img


def synthesize(c_re, c_im, c0, q, grid, out_dtype=torch.float32):
    """
    Real images c0 + 2 Re sum_k c_k exp(i q_k . r) on a square grid, (B, n, n) with [b, y, x].

    Phases are computed in float64 and reduced modulo 2 pi before the (out_dtype)
    trigonometric tables, which keeps ~1e-6 accuracy in float32 for |q.r| ~ 1e3.
    """
    coords = grid.coords(dtype=torch.float64, device=q.device)
    two_pi = 2.0 * math.pi
    phase_x = torch.remainder(q[..., 0, None] * coords, two_pi).to(out_dtype)     # (B, K, n)
    phase_y = torch.remainder(q[..., 1, None] * coords, two_pi).to(out_dtype)
    c_re = c_re.to(out_dtype)[..., None]
    c_im = c_im.to(out_dtype)[..., None]
    cos_y, sin_y = torch.cos(phase_y), torch.sin(phase_y)
    p_re = c_re * cos_y - c_im * sin_y                                              # (B, K, n_y)
    p_im = c_re * sin_y + c_im * cos_y
    left = torch.cat([p_re, -p_im], dim=1).transpose(1, 2)                          # (B, n_y, 2K)
    right = torch.cat([torch.cos(phase_x), torch.sin(phase_x)], dim=1)              # (B, 2K, n_x)
    return c0.to(out_dtype)[:, None, None] + 2.0 * torch.bmm(left, right)
