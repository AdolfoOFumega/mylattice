"""Shared test cases: lattice stacks and get_density settings.

The builders only use the API of the paper-baseline version of mylattice, so the
same cases generate the regression fixtures (generate_baseline.py) and drive the
tests of later versions.
"""
import inspect
import os
from unittest import mock

import numpy as np
import matplotlib.pyplot as plt

from mylattice import Lattice2D, MultiLattice


# --- Lattice stacks used in the paper ---

def nibr2_lattices():
    """NiBr2 on HOPG with the multiferroic stripe (Figure_NiBr2_HOPG/calculations/main.py)."""
    HOPG = Lattice2D(lattice_type="honeycomb", a=2.456, alpha=6.5 + 5.0)
    NiBr2 = Lattice2D(lattice_type="triangular", a=3.42, alpha=6.5)
    stripe = Lattice2D(lattice_type="stripe", a=27.7, alpha=6.5 + 57.0)
    return [HOPG, NiBr2, stripe], [0.3, 1.0, 0.2]


def snte_nbse2_cdw_lattices():
    """SnTe on 2H-NbSe2 with the 3x3 CDW (Figure_2_snte_nbse2/calculations_withcdw/main.py)."""
    a_nbse2 = 3.42
    basis_cdw = [[a_nbse2 * 0.5, a_nbse2 * 0.5 * np.sqrt(3.0) / 3.0]]
    SnTe = Lattice2D(lattice_type="rectangular", a=4.33, b=4.54, alpha=88.0)
    NbSe2 = Lattice2D(lattice_type="triangular", a=a_nbse2, alpha=88.0 + 14.0)
    CDW = Lattice2D(lattice_type="triangular", a=3.0 * a_nbse2, basis=basis_cdw, alpha=88.0 + 14.0)
    return [SnTe, NbSe2, CDW], [1.0, 0.04, 0.01]


def tase2_hopg_cdw_lattices():
    """1T-TaSe2 on HOPG with the sqrt(13) CDW (Figure_3_tase2/calculation/main.py)."""
    a_tase2 = 3.48
    HOPG = Lattice2D(lattice_type="honeycomb", a=2.456, alpha=-25.0 + 1.2)
    TaSe2 = Lattice2D(lattice_type="triangular", a=a_tase2, alpha=-25.0)
    CDW = Lattice2D(lattice_type="triangular", a=np.sqrt(13.0) * a_tase2, alpha=-25.0 + 13.897886248014)
    return [HOPG, TaSe2, CDW], [0.05, 0.1, 1.0]


def bilayer_lattices():
    """Two triangular lattices of Fig. 1 of the paper (6 and 5 Angstrom, 15 degrees)."""
    return [Lattice2D(lattice_type="triangular", a=6.0, alpha=0.0),
            Lattice2D(lattice_type="triangular", a=5.0, alpha=15.0)], [1.0, 1.0]


def single_lattice(kind):
    """One lattice of each supported type, rotated by a generic angle."""
    if kind == "rectangular":
        lattice = Lattice2D(lattice_type="rectangular", a=3.9, b=4.6, alpha=7.0)
    elif kind == "rectangular_ab_equal":
        lattice = Lattice2D(lattice_type="rectangular", a=4.0, b=4.0, alpha=7.0)
    elif kind == "oblique_none":
        lattice = Lattice2D(lattice_type="none", a1=[3.1, 0.0], a2=[1.2, 2.7],
                            basis=[[0.0, 0.0], [1.0, 0.9]], alpha=7.0, num_shells=3)
    else:
        lattice = Lattice2D(lattice_type=kind, a=3.3, alpha=7.0)
    return [lattice], [1.0]


SINGLE_KINDS = ["square", "triangular", "honeycomb", "honeycomb_r", "honeycomb_r2", "stripe",
                "rectangular", "rectangular_ab_equal", "oblique_none"]

FACTORS_O3 = dict(self_factors=[1.0, 0.8, 0.4], cross_factors=[0.0, 5.0, 2.0])

CASES = {
    "nibr2_paper": (nibr2_lattices, dict(grid_size=200, scan_area=140, order=3, gaussian_smearing=True,
                                         sigma=1.2, get_FFT=True, use_window=True, window="circular",
                                         **FACTORS_O3)),
    "nibr2_o3_raw": (nibr2_lattices, dict(grid_size=64, scan_area=60, order=3, get_FFT=True, **FACTORS_O3)),
    "nibr2_o4_hex": (nibr2_lattices, dict(grid_size=64, scan_area=60, order=4, get_FFT=True, use_window=True,
                                          window="hexagonal", self_factors=[1.0, 0.5, 0.3, 0.1],
                                          cross_factors=[0.0, 4.0, 2.0, 1.0])),
    "nibr2_first_order": (nibr2_lattices, dict(grid_size=48, scan_area=60, order=3, high_order=False,
                                               get_FFT=True, **FACTORS_O3)),
    "nibr2_unique_order": (nibr2_lattices, dict(grid_size=48, scan_area=60, order=3, unique_order=True,
                                                get_FFT=True, **FACTORS_O3)),
    "nibr2_default_factors": (nibr2_lattices, dict(grid_size=48, scan_area=60, order=3, get_FFT=True)),
    "nibr2_aliased": (nibr2_lattices, dict(grid_size=40, scan_area=140, order=3, get_FFT=True, **FACTORS_O3)),
    "snte_nbse2_cdw": (snte_nbse2_cdw_lattices, dict(grid_size=96, scan_area=72, order=3,
                                                     gaussian_smearing=True, sigma=1.2, get_FFT=True,
                                                     use_window=True, window="circular",
                                                     self_factors=[1.0, 0.8, 0.4],
                                                     cross_factors=[0.0, 15.0, 5.0])),
    "tase2_hopg_cdw": (tase2_hopg_cdw_lattices, dict(grid_size=96, scan_area=100, order=3, get_FFT=True,
                                                     use_window=True, window="circular",
                                                     self_factors=[1.0, 0.8, 0.4],
                                                     cross_factors=[0.0, 8.0, 5.0])),
    "bilayer_fig1": (bilayer_lattices, dict(grid_size=64, scan_area=100, order=3, get_FFT=True,
                                            self_factors=[1.0, 0.5, 0.25], cross_factors=[0.0, 1.0, 1.0])),
}
for _kind in SINGLE_KINDS:
    CASES["single_" + _kind] = (lambda kind=_kind: single_lattice(kind),
                                dict(grid_size=48, scan_area=30, order=3, get_FFT=True,
                                     self_factors=[1.0, 0.6, 0.3], cross_factors=[0.0, 1.0, 1.0]))

# Tiny case whose STM_density.txt is stored verbatim to pin the text format
TEXT_CASE = ("nibr2_text_n32", (nibr2_lattices, dict(grid_size=32, scan_area=40, order=2,
                                                     self_factors=[1.0, 0.8], cross_factors=[0.0, 5.0])))


def build(name):
    """Return a fresh MultiLattice and the get_density keyword arguments of a case."""
    if name == TEXT_CASE[0]:
        builder, kwargs = TEXT_CASE[1]
    else:
        builder, kwargs = CASES[name]
    lattices, intensity = builder()
    return MultiLattice(lattices, intensity=intensity), dict(kwargs, plot_density=False)


def legacy_kwargs():
    """Keyword arguments that select the legacy (paper) behaviour of get_density."""
    params = inspect.signature(MultiLattice.get_density).parameters
    return {"vacuum_decay": False} if "vacuum_decay" in params else {}


def run_captured(name, **extra):
    """Call get_density for a case and capture the arrays it would write to disk.

    numpy.savetxt and plt.show are patched, so nothing is written and nothing blocks.
    Returns a dict with 'density' (N, N) and, when the FFT is computed, 'log_fft'
    (N, N, the log1p magnitude written to STM_FFT.txt) and 'reciprocal_neighbors'.
    """
    ml, kwargs = build(name)
    kwargs.update(extra)
    captured = {}

    def fake_savetxt(fname, X, *args, **kw):
        captured[os.path.basename(str(fname))] = np.array(X, dtype=float, copy=True)

    with mock.patch("numpy.savetxt", fake_savetxt), mock.patch("matplotlib.pyplot.show"):
        ml.get_density(**kwargs)
    plt.close("all")

    n = kwargs["grid_size"]
    out = {"density": captured["STM_density.txt"][:, 2].reshape(n, n)}
    if "STM_FFT.txt" in captured:
        out["log_fft"] = captured["STM_FFT.txt"][:, 2].reshape(n, n)
        out["reciprocal_neighbors"] = captured["reciprocal_neighbors.txt"]
    return out
