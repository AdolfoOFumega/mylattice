import numpy as np
import matplotlib.pyplot as plt

def hex_window(shape, alpha=0.3, orientation="flat"):
    """
    Hexagonal Tukey/Hann-like window.
    alpha in [0,1]: 0 -> hard hex mask, 1 -> fully tapered.
    orientation: "flat" (flat top/bottom) or "pointy" (vertex up/down).
    """
    H, W = shape
    cy, cx = (H - 1) / 2.0, (W - 1) / 2.0

    # normalize grid to ~[-1,1] on the shorter side
    scale = 2.0 / min(H, W)
    y = (np.arange(H) - cy) * scale
    x = (np.arange(W) - cx) * scale
    X, Y = np.meshgrid(x, y)

    # base hex normals for "flat" orientation (0°, ±60°)
    u1 = np.array([1.0, 0.0])
    u2 = np.array([0.5,  np.sqrt(3)/2])
    u3 = np.array([-0.5, np.sqrt(3)/2])

    if orientation == "pointy":
        th = np.deg2rad(30.0)
        R = np.array([[np.cos(th), -np.sin(th)],
                      [np.sin(th),  np.cos(th)]])
        u1 = R @ u1; u2 = R @ u2; u3 = R @ u3

    # hex "radius" field: t<=1 is inside the hex
    t = np.maximum.reduce([
        np.abs(X*u1[0] + Y*u1[1]),
        np.abs(X*u2[0] + Y*u2[1]),
        np.abs(X*u3[0] + Y*u3[1]),
    ])

    r0 = 1.0 - float(alpha)        # start of taper
    w = np.zeros_like(t)
    inner = t <= r0
    rim = (t > r0) & (t < 1.0)
    w[inner] = 1.0
    if alpha > 0:
        w[rim] = 0.5 * (1 + np.cos(np.pi * (t[rim] - r0) / (1.0 - r0)))
    # outside stays 0
    return w

def circular_window(shape, alpha=0.3):
    """
    Circular Tukey/Hann-like window on a 2D grid.

    Parameters
    ----------
    shape : tuple (H, W)
        Size of the grid (image).
    alpha : float in [0,1]
        Fraction of the radius used for taper.
        alpha=0   -> hard circle
        alpha=1.0 -> fully tapered (Hann across full radius)
    """
    H, W = shape
    cy, cx = (H - 1) / 2.0, (W - 1) / 2.0

    # normalize coords so shorter side spans ~[-1,1]
    scale = 2.0 / min(H, W)
    y = (np.arange(H) - cy) * scale
    x = (np.arange(W) - cx) * scale
    X, Y = np.meshgrid(x, y)

    r = np.sqrt(X**2 + Y**2)

    r0 = 1.0 - alpha
    w = np.zeros_like(r)

    inner = r <= r0
    rim = (r > r0) & (r < 1.0)

    w[inner] = 1.0
    if alpha > 0:
        w[rim] = 0.5 * (1 + np.cos(np.pi * (r[rim] - r0) / (1.0 - r0)))
    return w

