"""Registry (lattice translations) of an experimental image from its off-grid Fourier coefficients.

The FFT magnitude does not depend on the translations of the lattices, but the real-space
image does. With the wavevectors q_k and bare coefficients c_k of the model, the
correlation with the image is

    R(f) = Re sum_k conj(X_k) c_k exp(-2 pi i sum_l N_kl . f_l),   X_k = sum_r w(r) I(r) exp(-i q_k . r)

where X_k is the exact DFT of the (windowed) image at the off-grid apparent wavevector q_k.
Lattices are placed one at a time (strongest first) by a grid search over f_l in [0, 1)^2,
then all translations are refined jointly.
"""
import math

import torch


def fourier_at(img, q, coords, window=None):
    """
    Exact DFT of an image (n, n) at arbitrary wavevectors q (K, 2), separably: X_k (K,) complex.
    coords: (n,) grid coordinates (Angstrom), rows are y and columns x.
    """
    img = img.to(torch.float64)
    if window is not None:
        img = img * window.to(torch.float64)
    coords = coords.to(torch.float64)
    ex = torch.exp(-1j * q[:, 0, None] * coords[None, :])            # (K, n_x)
    ey = torch.exp(-1j * q[:, 1, None] * coords[None, :])            # (K, n_y)
    return ((ey @ img.to(torch.complex128)) * ex).sum(dim=1)


def strongest_keys(coef_abs, n_keys):
    order = torch.argsort(coef_abs, descending=True)
    return order[:n_keys]


def correlation(X, c_bare, keys, frac):
    """R(f) for translations frac (..., L, 2): Re sum_k conj(X_k) c_k exp(-2 pi i N_k . f)."""
    phase = -2 * math.pi * torch.einsum("klj,...lj->...k", keys, frac)
    model = c_bare * torch.exp(1j * phase)
    return (torch.conj(X) * model).real.sum(dim=-1)


def estimate_registry(img, spectrum, fwd, grid, n_keys=120, grid_points=32, ref_order=None, window=None,
                      refine_steps=200):
    """
    Translations (L, 2) maximizing the correlation of the model with the image.

    Parameters
    ----------
    img : (n, n) tensor (leveled, standardized experimental image)
    spectrum : TorchSpectrum
    fwd : forward parameters (batch of one) without 'frac'
    grid : Grid
    """
    L = spectrum.n_lattices
    with torch.no_grad():
        recip = fwd["recip"].to(torch.float64)
        q = spectrum.wavevectors(recip)[0]
        c_re, c_im, _ = spectrum.coefficients(fwd["amps"], fwd["s"], fwd["c"], None)
        c = (c_re + 1j * c_im)[0]
        q_abs = torch.sqrt((q * q).sum(-1).clamp_min(1e-30))
        if fwd.get("z") is not None:
            from .torch_spectral import vacuum_decay
            c = c * vacuum_decay(q_abs[None], fwd["z"].to(torch.float64), spectrum.kappa)[0]
        q_app = q @ fwd["warp"][0].to(torch.float64) if fwd.get("warp") is not None else q
        inside = (q_app.abs() < grid.nyquist).all(dim=1)
        c = torch.where(inside, c, torch.zeros_like(c))
        sel = strongest_keys(c.abs(), n_keys)
        keys = spectrum.keys[sel]
        X = fourier_at(img, q_app[sel], grid.coords(), window)
        c = c[sel]

        # lattice order: strongest involvement first
        involvement = torch.stack([(c.abs() * (keys[:, l].abs().sum(-1) > 0)).sum() for l in range(L)])
        order = torch.argsort(involvement, descending=True).tolist()
        frac = torch.zeros(L, 2, dtype=torch.float64)
        u = torch.arange(grid_points, dtype=torch.float64) / grid_points
        candidates = torch.stack(torch.meshgrid(u, u, indexing="ij"), dim=-1).reshape(-1, 2)   # (G, 2)
        placed = []
        for l in order:
            placed.append(l)
            mask = torch.zeros(len(c), dtype=torch.bool)
            for m in placed:
                mask |= keys[:, m].abs().sum(-1) > 0
            # keys that only involve placed lattices
            others = [m for m in range(L) if m not in placed]
            for m in others:
                mask &= keys[:, m].abs().sum(-1) == 0
            if not mask.any():
                continue
            trial = frac.expand(len(candidates), L, 2).clone()
            trial[:, l] = candidates
            score = correlation(X[mask], c[mask], keys[mask], trial)
            frac[l] = candidates[torch.argmax(score)]

    # joint refinement of all translations
    frac = frac.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([frac], lr=0.01)
    scale = c.abs().sum() * X.abs().max()
    for _ in range(refine_steps):
        optimizer.zero_grad()
        loss = -correlation(X, c, keys, frac) / scale
        loss.backward()
        optimizer.step()
    frac = torch.remainder(frac.detach(), 1.0)
    score = float(correlation(X, c, keys, frac) / (c.abs().sum() * X.abs().max()))
    return frac, score
