"""Matplotlib colormaps as Bokeh palettes (so that the GUI looks like the figures of the paper)."""
from functools import lru_cache

import numpy as np

STM_COLORMAPS = ["Blues_r", "gray", "afmhot", "copper", "YlOrBr_r", "viridis", "inferno", "cividis", "RdBu_r"]
FFT_COLORMAPS = ["gray_r", "gray", "Greys", "inferno", "magma", "viridis", "bone_r"]


@lru_cache(maxsize=32)
def palette(name, n=256):
    """List of n hex colours of a matplotlib colormap."""
    import matplotlib
    cmap = matplotlib.colormaps[name]
    rgb = (np.asarray(cmap(np.linspace(0, 1, n)))[:, :3] * 255).round().astype(int)
    return tuple("#%02x%02x%02x" % tuple(c) for c in rgb)
