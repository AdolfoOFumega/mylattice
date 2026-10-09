"""Behaviour of get_density: files, return values, defaults and fixed bugs."""
import os
import subprocess
import sys
import warnings

import numpy as np
import pytest

import cases
from mylattice import Lattice2D, MultiLattice

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
SMALL = dict(grid_size=32, scan_area=40, order=3, self_factors=[1.0, 0.8, 0.4], cross_factors=[0.0, 5.0, 2.0],
             plot_density=False)


def _nibr2():
    lattices, intensity = cases.nibr2_lattices()
    return MultiLattice(lattices, intensity)


def test_default_call_writes_density_and_returns_none(in_tmp):
    assert _nibr2().get_density(**SMALL) is None
    assert sorted(os.listdir(".")) == ["STM_density.txt"]
    with open("STM_density.txt") as f:
        assert f.readline().strip() == "# x\ty\tdensity"


def test_save_txt_false_writes_nothing(in_tmp):
    _nibr2().get_density(get_FFT=True, mark_orders=True, save_txt=False, **SMALL)
    assert os.listdir(".") == []


def test_fft_files_and_markers(in_tmp):
    _nibr2().get_density(get_FFT=True, mark_orders=True, **SMALL)
    assert sorted(os.listdir(".")) == ["STM_FFT.txt", "STM_density.txt", "harmonic_peaks.txt",
                                       "reciprocal_neighbors.txt"]
    peaks = np.loadtxt("harmonic_peaks.txt")
    assert set(peaks[:, 3].astype(int)) <= {2, 3} and len(peaks) > 0


def test_default_is_vacuum_decay_two_angstrom(in_tmp):
    default = _nibr2().get_density(return_arrays=True, save_txt=False, **SMALL)[0]
    explicit = _nibr2().get_density(return_arrays=True, save_txt=False, vacuum_decay=True, z_tip=2.0, **SMALL)[0]
    legacy = _nibr2().get_density(return_arrays=True, save_txt=False, vacuum_decay=False, **SMALL)[0]
    np.testing.assert_array_equal(default, explicit)
    assert np.max(np.abs(default - legacy)) > 1e-2


def test_return_arrays(in_tmp):
    density, X, Y, magnitude, kx, ky = _nibr2().get_density(return_arrays=True, save_txt=False, **SMALL)
    assert density.shape == X.shape == Y.shape == (32, 32)
    assert magnitude is None and kx is None and ky is None
    density, X, Y, magnitude, kx, ky = _nibr2().get_density(return_arrays=True, save_txt=False, get_FFT=True, **SMALL)
    assert magnitude.shape == (32, 32) and kx.shape == ky.shape == (32,)
    dx = X[0, 1] - X[0, 0]
    np.testing.assert_allclose(kx, 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(32, d=dx)))


def test_fft_text_columns(in_tmp):
    ml = _nibr2()
    _, X, Y, magnitude, kx, ky = ml.get_density(get_FFT=True, return_arrays=True, **SMALL)
    legacy = np.loadtxt("STM_FFT.txt")
    np.testing.assert_allclose(legacy[:, 0], X.flatten(), rtol=1e-6)      # original layout kept by default
    np.testing.assert_allclose(legacy[:, 1], Y.flatten(), rtol=1e-6)
    ml.get_density(get_FFT=True, fft_txt_kspace=True, **SMALL)
    kspace = np.loadtxt("STM_FFT.txt")
    KX, KY = np.meshgrid(kx, ky)
    np.testing.assert_allclose(kspace[:, 0], KX.flatten(), rtol=1e-6)
    np.testing.assert_allclose(kspace[:, 1], KY.flatten(), rtol=1e-6)
    np.testing.assert_allclose(kspace[:, 2], np.log1p(magnitude.flatten()), rtol=1e-6)


def test_unknown_window_raises(in_tmp):
    with pytest.raises(ValueError, match="window"):
        _nibr2().get_density(get_FFT=True, use_window=True, window="square", save_txt=False, **SMALL)


def test_numpy_array_intensity(in_tmp):
    lattices, intensity = cases.nibr2_lattices()
    a = MultiLattice(lattices, np.array(intensity)).get_density(return_arrays=True, save_txt=False, **SMALL)[0]
    b = MultiLattice(lattices, intensity).get_density(return_arrays=True, save_txt=False, **SMALL)[0]
    np.testing.assert_array_equal(a, b)


def test_positional_arguments_keep_their_meaning(in_tmp):
    ml = _nibr2()
    ml.get_density(32, 40, False, 0.5, True, 3, False, [1.0, 0.8, 0.4], [0.0, 5.0, 2.0], False, "copper", False)
    positional = np.loadtxt("STM_density.txt")
    ml.get_density(**SMALL)
    np.testing.assert_array_equal(positional, np.loadtxt("STM_density.txt"))


def test_first_reciprocal_neighbors():
    lattice = Lattice2D(lattice_type="triangular", a=3.0)
    shell = lattice.get_first_reciprocal_neighbors()
    assert len(shell) == 6
    np.testing.assert_allclose(np.linalg.norm(shell, axis=1), 4 * np.pi / (np.sqrt(3) * 3.0))


@pytest.mark.parametrize("kind", cases.SINGLE_KINDS)
def test_lattices_build_without_warnings(kind):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        cases.single_lattice(kind)


def test_import_without_numba():
    code = ("import sys; sys.modules['numba'] = None; sys.path.insert(0, %r); "
            "import mylattice; print(mylattice.MultiLattice.__name__)" % SRC)
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "MultiLattice"
