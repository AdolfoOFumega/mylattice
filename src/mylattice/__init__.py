"""
mylattice: high-order moire modulations of van der Waals heterostructures and their STM images.

Start here (see README.md and the tutorials/ folder):

    from mylattice import Layer, Heterostructure, analysis
    system = Heterostructure([Layer.from_material("graphite", name="HOPG", angle=11.2, amplitude=0.4),
                              Layer.from_material("NiBr2", a=3.36, angle=6.6)], order=3, beta=1.0, gamma=1.0, z=2.0)
    system.simulate(size=100, pixels=256).plot()

Command line: `mylattice --help` (simulate, compare with a measured image, fit, list of materials).
Machine-learning inference: `mylattice-ml --help` (needs PyTorch; see docs/ml_inference.md).
"""

from .heterostructure import HarmonicTable, Heterostructure, Layer, Simulation
from .lattices import Lattice2D, MultiLattice
from .materials import MATERIALS, SUPERSTRUCTURES, get_material
from .spectral import HarmonicStructure, Spectrum, decay_constant, exponential_coefficients, vacuum_decay_factor
from .windows_fft import density_fft
from . import analysis

__all__ = ["Layer", "Heterostructure", "Simulation", "HarmonicTable", "analysis",
           "MATERIALS", "SUPERSTRUCTURES", "get_material",
           "Lattice2D", "MultiLattice", "HarmonicStructure", "Spectrum",
           "decay_constant", "exponential_coefficients", "vacuum_decay_factor", "density_fft"]

__version__ = "0.4.0"
