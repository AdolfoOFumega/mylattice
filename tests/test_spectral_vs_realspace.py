"""Without damping, the exact spectrum reproduces the real-space products (including aliasing)."""
import numpy as np
import pytest

import cases
from mylattice import Lattice2D, MultiLattice

PHYSICS_KEYS = ("grid_size", "scan_area", "gaussian_smearing", "sigma", "high_order", "order",
                "unique_order", "self_factors", "cross_factors")


def _physics(kwargs):
    return {k: v for k, v in kwargs.items() if k in PHYSICS_KEYS}


@pytest.mark.parametrize("name", list(cases.CASES))
def test_spectral_equals_realspace(name):
    ml, kwargs = cases.build(name)
    rs, x, y = ml.compute_density(method="realspace", vacuum_decay=False, **_physics(kwargs))
    sp, x2, y2 = ml.compute_density(method="spectral", vacuum_decay=False, **_physics(kwargs))
    np.testing.assert_array_equal(x, x2)
    np.testing.assert_allclose(sp, rs, rtol=0, atol=1e-10)


@pytest.mark.parametrize("name", ["nibr2_o3_raw", "snte_nbse2_cdw", "tase2_hopg_cdw"])
def test_translations_match_basis_shifts(name):
    ml, kwargs = cases.build(name)
    shifts = np.random.default_rng(0).random((len(ml.lattices), 2))
    rs, _, _ = ml.compute_density(method="realspace", vacuum_decay=False, frac_shifts=shifts, **_physics(kwargs))
    sp, _, _ = ml.compute_density(method="spectral", vacuum_decay=False, frac_shifts=shifts, **_physics(kwargs))
    np.testing.assert_allclose(sp, rs, rtol=0, atol=1e-10)
    unshifted, _, _ = ml.compute_density(method="spectral", vacuum_decay=False, **_physics(kwargs))
    assert np.max(np.abs(sp - unshifted)) > 1e-3


def test_non_hermitian_fallback_matches_realspace():
    lattice = Lattice2D(lattice_type="triangular", a=3.0, alpha=10.0)
    lattice.reciprocal_neighbors = [G for G in lattice.reciprocal_neighbors
                                    if G[0] > 1e-12 or (abs(G[0]) <= 1e-12 and G[1] > 0)]
    ml = MultiLattice([lattice, Lattice2D(lattice_type="stripe", a=13.0, alpha=40.0)], [1.0, 0.5])
    kwargs = dict(grid_size=40, scan_area=30, order=3, self_factors=[1.0, 0.5, 0.2], cross_factors=[0.0, 2.0, 1.0])
    assert not ml.harmonic_structure(3).hermitian
    rs, _, _ = ml.compute_density(method="realspace", vacuum_decay=False, **kwargs)
    sp, _, _ = ml.compute_density(method="spectral", vacuum_decay=False, **kwargs)
    np.testing.assert_allclose(sp, rs, rtol=0, atol=1e-10)


def test_get_density_spectral_matches_baseline_arrays(in_tmp):
    """The full get_density pipeline (FFT included) on the exact spectrum, decay off."""
    out_rs = cases.run_captured("nibr2_paper", vacuum_decay=False, method="realspace")
    out_sp = cases.run_captured("nibr2_paper", vacuum_decay=False, method="spectral")
    np.testing.assert_allclose(out_sp["density"], out_rs["density"], rtol=0, atol=1e-10)
    np.testing.assert_allclose(out_sp["log_fft"], out_rs["log_fft"], rtol=1e-8, atol=1e-8)
