"""
Example systems shipped with mylattice (the systems of the paper and a few common moire heterostructures).

    from mylattice.examples import EXAMPLES, load_system, synthetic_image
    system, image_settings = load_system("nibr2_hopg")         # Heterostructure, {'size': A, 'pixels': n}
    image = synthetic_image("nibr2_hopg", noise=0.1)           # an STMImage that looks like a measurement
"""
import os

import numpy as np

from .heterostructure import Heterostructure
from .io import STMImage

FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "systems")

# key: (title, description)
EXAMPLES = {
    "fig1_bilayer": ("Fig. 1 bilayer", "two triangular lattices (6 and 5 A) twisted by 15 deg (paper, Fig. 1)"),
    "nibr2_hopg": ("NiBr2 on HOPG", "multiferroic NiBr2 monolayer on graphite with its stripe order (paper, Fig. 3)"),
    "snte_nbse2": ("SnTe on NbSe2", "relaxed bilayer SnTe on 2H-NbSe2 with a unidirectional CDW (paper, Fig. 4)"),
    "tase2_hopg": ("TaSe2 on HOPG", "1T-TaSe2 with its sqrt13 star-of-David CDW on graphite (paper, Fig. 5)"),
    "twisted_bilayer_graphene": ("twisted bilayer graphene", "two graphene layers at the magic angle (1.1 deg)"),
    "graphene_hbn": ("graphene on hBN", "aligned graphene on hBN (1.8 % lattice mismatch)"),
    "mos2_wse2": ("MoS2 on WSe2", "aligned MoS2 on WSe2 (3.7 % lattice mismatch)"),
}


def load_system(name):
    """(Heterostructure, image settings {'size', 'pixels'}) of an example (see EXAMPLES)."""
    if name not in EXAMPLES:
        raise KeyError(f"unknown example {name!r}; examples: {', '.join(EXAMPLES)}")
    system = Heterostructure.from_file(os.path.join(FOLDER, f"{name}.yaml"))
    settings = dict(getattr(system, "image_settings", {}) or {})
    settings.setdefault("size", 100.0)
    settings.setdefault("pixels", 256)
    return system, settings


def synthetic_image(name_or_system, size=None, pixels=None, noise=0.1, line_noise=0.05, seed=0):
    """
    A synthetic 'measurement' of an example (or of a Heterostructure): the simulated image with white noise and
    scan-line offsets (in units of the standard deviation of the image), as an STMImage. For demonstrations.
    """
    if isinstance(name_or_system, str):
        system, settings = load_system(name_or_system)
    else:
        system, settings = name_or_system, {"size": 100.0, "pixels": 256}
    size = float(size or settings["size"])
    pixels = int(pixels or settings["pixels"])
    image = system.simulate(size=size, pixels=pixels).image
    image = (image - image.mean()) / max(image.std(), 1e-12)
    rng = np.random.default_rng(seed)
    image = image + noise * rng.standard_normal(image.shape) + line_noise * rng.standard_normal((pixels, 1))
    return STMImage(image, size / pixels, {"path": f"synthetic {system.name or 'system'}", "synthetic": True})
