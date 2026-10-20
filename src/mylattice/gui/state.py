"""State shared by the pages of the GUI (one AppState per browser session)."""
import numpy as np
import param

from ..heterostructure import Heterostructure, Layer


def first_order_kmax(system):
    """Largest first-order wavevector of the layers of a system (1/Angstrom)."""
    longest = 0.0
    for lattice in system.lattices():
        g = np.asarray(lattice.first_shell_neighbors, dtype=float).reshape(-1, 2)
        if len(g):
            longest = max(longest, float(np.hypot(g[:, 0], g[:, 1]).max()))
    return longest


def aliased_layers(system, dx):
    """[(layer name, |g1|)] of the layers whose first-order peaks lie beyond the Nyquist wavevector pi / dx of a
    grid of pixel size dx (they fold back into the FFT of the image)."""
    nyquist = np.pi / dx
    out = []
    for layer, lattice in zip(system.layers, system.lattices()):
        g = np.asarray(lattice.first_shell_neighbors, dtype=float).reshape(-1, 2)
        q = float(np.hypot(g[:, 0], g[:, 1]).max()) if len(g) else 0.0
        if q > nyquist:
            out.append((layer.name, q))
    return out


def new_system():
    """The system a session starts with: one triangular lattice (a = 3 A), to be edited or replaced by an example."""
    return Heterostructure([Layer("lattice", "triangular", a=3.0, angle=0.0, amplitude=1.0)], order=3, beta=1.0,
                           gamma=1.0, z=2.0, name="new system")


class AppState(param.Parameterized):
    """The system of step 1, the display settings, and the data / network / result of the inference."""

    system = param.Parameter(doc="Heterostructure of step 1")
    version = param.Integer(0, doc="increases at every change of the system")
    size = param.Number(100.0, bounds=(1.0, None), doc="width of the simulated image (Angstrom)")
    pixels = param.Integer(256, bounds=(16, 2048))
    cmap_stm = param.String("Blues_r")
    cmap_fft = param.String("gray_r")
    kmax_auto = param.Boolean(True)
    kmax = param.Number(3.0, bounds=(0.05, None))
    fft_contrast = param.Range((55.0, 99.95))
    display = param.Integer(0, doc="increases at every change of the display settings")
    scan = param.Parameter(doc="ScanFile of the loaded data")
    image = param.Parameter(doc="STMImage of the chosen channel")
    network = param.Parameter(doc="NetworkInfo chosen for the inference")
    result = param.Parameter(doc="last InferenceResult")

    def __init__(self, **params):
        super().__init__(**params)
        if self.system is None:                      # a neutral start; the examples are loaded on page 1
            self.system, self.size, self.pixels = new_system(), 100.0, 256

    def set_system(self, system, size=None, pixels=None):
        """Replace the system (and optionally the scan size and pixels); notifies all pages."""
        with param.parameterized.discard_events(self):
            if size is not None:
                self.size = float(size)
            if pixels is not None:
                self.pixels = int(pixels)
        self.system = system
        self.version += 1

    def changed(self):
        """The system was modified in place."""
        self.version += 1

    def effective_kmax(self, dx=None):
        """FFT range: the chosen kmax, or automatic (within Nyquist): 1.3 times the first-order wavevectors, where the
        moire and its satellites are; for a system of a single layer (no moire) up to its visible higher-order
        harmonics, the Bragg peaks of the higher Brillouin zones (relative amplitude >= 0.2 %)."""
        dx = dx or self.size / self.pixels
        nyquist = np.pi / dx
        if not self.kmax_auto:
            return float(min(self.kmax, nyquist))
        first = first_order_kmax(self.system)
        if first <= 0:
            return float(nyquist)
        kmax = 1.3 * first
        if len(self.system.layers) == 1 and self.system.order > 1:
            peaks = self.system.peaks(min_amplitude=2e-3, max_q=nyquist)
            if len(peaks["q_abs"]):
                kmax = max(kmax, 1.1 * float(np.max(peaks["q_abs"])))
        return float(min(nyquist, kmax))
