"""Image loading for the ML inference: see mylattice.io (moved there; no torch needed)."""
import os

from ..io import *  # noqa: F401,F403
from ..io import (CREATEC_HEADER_BYTES, IMAGE_EXTENSIONS, STMImage, load_image, open_scan,  # noqa: F401
                  read_createc_dat, to_grid)


def experiment_image(config, path=None, scan_size=None, channel=None, log=None):
    """
    Load the experimental image of a config (path overrides experiment.path).

    The scan size is, in this order: `scan_size` (explicit), the size stored in the file (raw .dat/.sxm, .npz,
    text matrices with a width line), the scale bar or experiment.scan_size of the config (rendered images, .npy).
    A config scan_size that disagrees with the size stored in the file by more than 1 % is ignored, with a message.
    """
    spec = config.experiment
    path = path or spec.get("path")
    if not path:
        raise ValueError("No experimental image: set experiment.path or pass a path")
    path = os.path.expandvars(path)
    scan = open_scan(path)
    channel = spec.get("channel", 0) if channel is None else channel
    if scan_size is not None:
        return scan.image(channel, scan_size=scan_size, colormap=spec.get("colormap", "luminance"),
                          origin=spec.get("origin", "upper"), crop=spec.get("crop"))
    if scan.has_size:
        image = scan.image(channel, origin=spec.get("origin", "upper"), crop=spec.get("crop"))
        configured = spec.get("scan_size")
        if configured and log is not None:
            stored = image.dx * (scan.shape[1] if not spec.get("crop") else image.shape[1])
            width = scan.size_A if scan.size_A is not None else stored
            if abs(float(configured) - width) > 0.01 * width:
                log(f"note: the file gives a scan width of {width:.2f} A; experiment.scan_size = {configured} of the "
                    f"config is ignored (use --scan-size to override the file)")
        return image
    bar = spec.get("scale_bar", {})
    return scan.image(channel, scan_size=spec.get("scan_size"), scale_bar_length=bar.get("length_A") if bar else None,
                      colormap=spec.get("colormap", "luminance"), origin=spec.get("origin", "upper"),
                      crop=spec.get("crop"))
