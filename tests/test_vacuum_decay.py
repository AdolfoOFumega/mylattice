"""Tersoff-Hamann vacuum decay applied to the exact harmonic spectrum."""
import numpy as np
import pytest

import cases
from mylattice import Lattice2D, MultiLattice
from mylattice.spectral import decay_constant, gaussian_blur_factor, vacuum_decay_factor

O3 = dict(order=3, self_factors=[1.0, 0.8, 0.4], cross_factors=[0.0, 5.0, 2.0])


def test_decay_constant():
    assert decay_constant(4.5) == pytest.approx(1.0868, abs=1e-4)
    assert decay_constant(1.0) == pytest.approx(0.5123167)
    with pytest.raises(ValueError):
        decay_constant(0.0)


def test_decay_factor_shape():
    kappa = decay_constant(4.5)
    q = np.linspace(0.0, 10.0, 201)
    D = vacuum_decay_factor(q, 3.0, kappa=kappa)
    assert D[0] == 1.0
    assert np.all(np.diff(D) < 0)
    assert vacuum_decay_factor(2.0, 1.0) > vacuum_decay_factor(2.0, 2.0) > vacuum_decay_factor(2.0, 3.0)
    np.testing.assert_array_equal(vacuum_decay_factor(q, 0.0), np.ones_like(q))
    # stable form equals the textbook form
    naive = np.exp(-3.0 * (np.sqrt(4 * kappa**2 + q**2) - 2 * kappa))
    np.testing.assert_allclose(D, naive, rtol=1e-12)
    # small-q limit: Gaussian exp(-z q^2 / (4 kappa))
    small = 1e-3
    assert np.log(vacuum_decay_factor(small, 3.0, kappa=kappa)) == pytest.approx(-3.0 * small**2 / (4 * kappa), rel=1e-6)
    # kappa overrides the work function
    assert vacuum_decay_factor(1.0, 2.0, kappa=1.0, work_function=100.0) == pytest.approx(
        vacuum_decay_factor(1.0, 2.0, kappa=1.0))


def test_decay_factor_values_nibr2():
    # Values quoted in the plan / docs for z = 3 Angstrom and phi = 4.5 eV
    q = np.array([2 * np.pi / 27.7, 0.861, 4 * np.pi / (np.sqrt(3) * 3.42), 4 * np.pi / (np.sqrt(3) * 2.456)])
    np.testing.assert_allclose(vacuum_decay_factor(q, 3.0), [0.97, 0.61, 0.075, 0.011], rtol=0.03)


@pytest.mark.parametrize("bad", [dict(z_tip=-1.0), dict(z_tip=None), dict(z_tip=1.0, kappa=0.0),
                                 dict(z_tip=1.0, work_function=-1.0)])
def test_decay_factor_errors(bad):
    with pytest.raises(ValueError):
        vacuum_decay_factor(1.0, **bad)


def test_zero_distance_is_identity():
    lattices, intensity = cases.nibr2_lattices()
    ml = MultiLattice(lattices, intensity)
    decayed, _, _ = ml.compute_density(grid_size=64, scan_area=60, vacuum_decay=True, z_tip=0.0, **O3)
    legacy, _, _ = ml.compute_density(grid_size=64, scan_area=60, vacuum_decay=False, **O3)
    np.testing.assert_allclose(decayed, legacy, rtol=0, atol=1e-10)


def test_coefficients_are_damped_at_their_true_wavevector():
    lattices, intensity = cases.nibr2_lattices()
    ml = MultiLattice(lattices, intensity)
    spectrum = ml.compute_spectrum(vacuum_decay=True, z_tip=2.5, **O3)
    q_abs = np.hypot(spectrum.q[:, 0], spectrum.q[:, 1])
    np.testing.assert_allclose(spectrum.damping, vacuum_decay_factor(q_abs, 2.5), rtol=1e-14)
    np.testing.assert_allclose(spectrum.coef, spectrum.coef_bare * spectrum.damping, rtol=1e-14)

    # moire g_H - g_N: damped by D(|g_H - g_N|), not by D(|g_H|) D(|g_N|)
    moire = (spectrum.lattice_mask == 0b011) & (spectrum.order == 2)
    shortest = moire & np.isclose(q_abs, q_abs[moire].min())
    g_hopg, g_nibr2 = 4 * np.pi / (np.sqrt(3) * 2.456), 4 * np.pi / (np.sqrt(3) * 3.42)
    np.testing.assert_allclose(spectrum.damping[shortest], vacuum_decay_factor(0.8613, 2.5), rtol=1e-3)
    assert np.all(spectrum.damping[shortest] > 10 * vacuum_decay_factor(g_hopg, 2.5) * vacuum_decay_factor(g_nibr2, 2.5))


def test_first_order_decay_equals_damped_amplitudes():
    """With only first order, the decay rescales each single-shell lattice by D(|G|)."""
    lattices, intensity = cases.nibr2_lattices()
    z = 2.0
    shells = [4 * np.pi / (np.sqrt(3) * 2.456), 4 * np.pi / (np.sqrt(3) * 3.42), 2 * np.pi / 27.7]
    damped = [A * vacuum_decay_factor(G, z) for A, G in zip(intensity, shells)]
    kwargs = dict(grid_size=64, scan_area=60, high_order=False, order=1)
    decayed, _, _ = MultiLattice(lattices, intensity).compute_density(vacuum_decay=True, z_tip=z, **kwargs)
    reference, _, _ = MultiLattice(lattices, damped).compute_density(vacuum_decay=False, **kwargs)
    np.testing.assert_allclose(decayed, reference, rtol=0, atol=1e-10)


def test_synthesis_places_damped_coefficients_on_the_right_wavevectors():
    """Least-squares Fourier analysis of the synthesized field recovers c * D for every G."""
    lattice = Lattice2D(lattice_type="triangular", a=3.3, alpha=17.0)
    ml = MultiLattice([lattice], [0.8])
    spectrum = ml.compute_spectrum(order=1, high_order=False, vacuum_decay=True, z_tip=1.5,
                                   frac_shifts=[[0.2, 0.7]])
    x = np.linspace(-15, 15, 41)
    X, Y = np.meshgrid(x, x)
    field = spectrum.evaluate(x, x)
    half = spectrum.half
    phases = spectrum.q[half, 0][None, :] * X.reshape(-1, 1) + spectrum.q[half, 1][None, :] * Y.reshape(-1, 1)
    design = np.hstack([np.ones((X.size, 1)), 2 * np.cos(phases), -2 * np.sin(phases)])
    solution = np.linalg.lstsq(design, field.reshape(-1), rcond=None)[0]
    recovered = solution[1:1 + half.sum()] + 1j * solution[1 + half.sum():]
    np.testing.assert_allclose(recovered, spectrum.coef[half], atol=1e-10)
    np.testing.assert_allclose(np.abs(recovered), 0.4 * vacuum_decay_factor(4 * np.pi / (np.sqrt(3) * 3.3), 1.5),
                               rtol=1e-10)


def test_atomic_peaks_fade_faster_than_moire():
    lattices, intensity = cases.nibr2_lattices()
    ml = MultiLattice(lattices, intensity)
    ratios = []
    for z in [0.0, 1.0, 2.0, 3.0, 5.0]:
        table = ml.compute_spectrum(vacuum_decay=True, z_tip=z, **O3).peak_table(min_rel_amplitude=0.0)
        hopg = table["amplitude"][(table["lattice_mask"] == 0b001) & (table["order"] == 1)].max()
        moire = table["amplitude"][(table["lattice_mask"] == 0b011) & (table["order"] == 2)].max()
        ratios.append(hopg / moire)
    assert np.all(np.diff(ratios) < 0)


def test_spectral_sigma_is_an_exact_gaussian_blur():
    lattices, intensity = cases.nibr2_lattices()
    ml = MultiLattice(lattices, intensity)
    spectrum = ml.compute_spectrum(vacuum_decay=False, spectral_sigma=0.7, **O3)
    q_abs = np.hypot(spectrum.q[:, 0], spectrum.q[:, 1])
    np.testing.assert_allclose(spectrum.damping, gaussian_blur_factor(q_abs, 0.7), rtol=1e-14)
    both = ml.compute_spectrum(vacuum_decay=True, z_tip=2.0, spectral_sigma=0.7, **O3)
    np.testing.assert_allclose(both.damping, gaussian_blur_factor(q_abs, 0.7) * vacuum_decay_factor(q_abs, 2.0),
                               rtol=1e-14)


def test_realspace_method_rejects_damping():
    lattices, intensity = cases.nibr2_lattices()
    ml = MultiLattice(lattices, intensity)
    with pytest.raises(ValueError, match="spectral"):
        ml.compute_density(grid_size=32, scan_area=30, method="realspace", vacuum_decay=True)
    with pytest.raises(ValueError, match="Unknown method"):
        ml.compute_density(grid_size=32, scan_area=30, method="fourier")
