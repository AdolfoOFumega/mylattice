"""Image loading for the ML inference: see mylattice.io (moved there; no torch needed)."""
import os

from ..io import *  # noqa: F401,F403
from ..io import CREATEC_HEADER_BYTES, IMAGE_EXTENSIONS, STMImage, load_image, read_createc_dat, to_grid  # noqa: F401


def experiment_image(config, path=None):
    """Load the experimental image of a config (path overrides experiment.path)."""
    spec = config.experiment
    path = path or spec.get("path")
    if not path:
        raise ValueError("No experimental image: set experiment.path or pass a path")
    if os.path.splitext(path)[1].lower() == ".npz":          # data + dx: complete
        return load_image(os.path.expandvars(path))
    bar = spec.get("scale_bar", {})
    return load_image(os.path.expandvars(path), scan_size=spec.get("scan_size"),
                      scale_bar_length=bar.get("length_A") if bar else None,
                      colormap=spec.get("colormap", "luminance"), origin=spec.get("origin", "upper"),
                      crop=spec.get("crop"), channel=spec.get("channel", 0))
