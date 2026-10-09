"""Batched real and reciprocal lattice vectors (torch), with the conventions of Lattice2D."""
import math

import torch

SQRT3_2 = math.sqrt(3.0) / 2.0


def real_vectors(lattice_type, a, b=None, alpha=None):
    """
    Primitive vectors a1, a2 (each (B, 2)) of rotated lattices, as built by Lattice2D.

    Parameters
    ----------
    lattice_type : str
        'square', 'triangular', 'honeycomb', 'honeycomb_r', 'honeycomb_r2', 'stripe' or 'rectangular'.
    a : tensor (B,)
        Lattice constant (stripe: period) in Angstrom.
    b : tensor (B,), optional
        Second lattice constant of rectangular lattices.
    alpha : tensor (B,), optional
        Rotation angle in degrees.
    """
    zero = torch.zeros_like(a)
    if lattice_type == "square":
        a1, a2 = (a, zero), (zero, a)
    elif lattice_type in ("triangular", "honeycomb", "honeycomb_r2"):
        a1, a2 = (a, zero), (-0.5 * a, SQRT3_2 * a)
    elif lattice_type == "honeycomb_r":
        a1, a2 = (-SQRT3_2 * a, 0.5 * a), (SQRT3_2 * a, 0.5 * a)
    elif lattice_type == "stripe":
        a1, a2 = (a, zero), (zero, a / 10.0)
    elif lattice_type == "rectangular":
        if b is None:
            raise ValueError("rectangular lattices need b")
        a1, a2 = (a, zero), (zero, b)
    else:
        raise ValueError(f"Unsupported lattice type {lattice_type!r}")
    a1 = torch.stack(a1, dim=-1)
    a2 = torch.stack(a2, dim=-1)
    if alpha is not None:
        a1 = rotate(a1, alpha)
        a2 = rotate(a2, alpha)
    return a1, a2


def rotate(v, alpha):
    """Rotate vectors v (B, 2) by angles alpha (B,) in degrees."""
    t = torch.deg2rad(alpha)
    c, s = torch.cos(t), torch.sin(t)
    return torch.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]], dim=-1)


def reciprocal_vectors(a1, a2):
    """Reciprocal basis (B, 2, 2), [:, j] = b_j, with b_i . a_j = 2 pi delta_ij."""
    area = a1[..., 0] * a2[..., 1] - a1[..., 1] * a2[..., 0]
    b1 = 2.0 * math.pi * torch.stack([a2[..., 1], -a2[..., 0]], dim=-1) / area[..., None]
    b2 = 2.0 * math.pi * torch.stack([-a1[..., 1], a1[..., 0]], dim=-1) / area[..., None]
    return torch.stack([b1, b2], dim=-2)


def lattice_reciprocal(lattice_type, a, b=None, alpha=None):
    """Reciprocal basis (B, 2, 2) of a batch of rotated lattices of one type."""
    return reciprocal_vectors(*real_vectors(lattice_type, a, b, alpha))


def wrap_angle(theta, period):
    """Wrap angles (degrees) to [-period/2, period/2)."""
    return torch.remainder(theta + 0.5 * period, period) - 0.5 * period
