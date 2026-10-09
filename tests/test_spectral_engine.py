"""Internals of the exact harmonic spectrum (mylattice.spectral)."""
import itertools

import numpy as np
import pytest

import cases
from mylattice import Lattice2D, MultiLattice
from mylattice import spectral
from mylattice.spectral import (HarmonicStructure, fractional_basis, included_orders, reciprocal_indices,
                                sparse_powers, structure_factors)


@pytest.mark.parametrize("kind", cases.SINGLE_KINDS)
def test_reciprocal_indices_and_fractional_basis_round_trip(kind):
    (lattice,), _ = cases.single_lattice(kind)
    n = reciprocal_indices(lattice)
    G = n[:, :1] * lattice.b1 + n[:, 1:] * lattice.b2
    np.testing.assert_allclose(G, np.array(lattice.reciprocal_neighbors), atol=1e-12)
    f = fractional_basis(lattice)
    tau = f[:, :1] * lattice.a1 + f[:, 1:] * lattice.a2
    np.testing.assert_allclose(tau, np.array(lattice.basis), atol=1e-12)


def test_non_lattice_wavevector_is_rejected():
    lattice = Lattice2D(lattice_type="triangular", a=3.0)
    lattice.reciprocal_neighbors = [G * 1.1 for G in lattice.reciprocal_neighbors]
    with pytest.raises(ValueError, match="vacuum_decay=False"):
        reciprocal_indices(lattice)


def test_structure_factors_honeycomb_and_cdw():
    honeycomb = Lattice2D(lattice_type="honeycomb", a=2.456, alpha=11.5)
    S = structure_factors(reciprocal_indices(honeycomb), fractional_basis(honeycomb))
    np.testing.assert_allclose(np.abs(S), 1.0, atol=1e-12)          # first shell: |1 + e^{-2 pi i/3 ...}| = 1

    (_, _, cdw), _ = cases.snte_nbse2_cdw_lattices()
    f = fractional_basis(cdw)
    np.testing.assert_allclose(f, [[2.0 / 9.0, 1.0 / 9.0]], atol=1e-12)
    n = reciprocal_indices(cdw)
    S = structure_factors(n, f)
    np.testing.assert_allclose(S, np.exp(-2j * np.pi * (2 * n[:, 0] + n[:, 1]) / 9.0), atol=1e-12)


def _brute_force_power(indices, values, m):
    """m-th power of a sparse plane-wave sum by explicit expansion over all m-tuples."""
    out = {}
    for combo in itertools.product(range(len(values)), repeat=m):
        key = tuple(np.sum(indices[list(combo)], axis=0)) if m else (0, 0)
        out[key] = out.get(key, 0.0) + np.prod(values[list(combo)])
    return {k: v for k, v in out.items() if abs(v) > 1e-12}


@pytest.mark.parametrize("kind,sizes", [("triangular", [1, 6, 19, 37, 61]), ("stripe", [1, 2, 3, 4, 5]),
                                        ("rectangular", [1, 4, 9, 16, 25])])
def test_power_support_sizes(kind, sizes):
    (lattice,), _ = cases.single_lattice(kind)
    n = reciprocal_indices(lattice)
    S = structure_factors(n, fractional_basis(lattice))
    powers = sparse_powers(n, S, 4)
    assert [len(v) for _, v in powers] == sizes


@pytest.mark.parametrize("kind", ["honeycomb", "oblique_none", "rectangular_ab_equal"])
def test_powers_match_brute_force_expansion(kind):
    (lattice,), _ = cases.single_lattice(kind)
    n = reciprocal_indices(lattice)
    S = structure_factors(n, fractional_basis(lattice))
    powers = sparse_powers(n, S, 3)
    for m in range(4):
        expected = _brute_force_power(n, S, m)
        keys, values = powers[m]
        got = {tuple(k): v for k, v in zip(keys, values)}
        assert set(got) == set(expected)
        for k in expected:
            assert abs(got[k] - expected[k]) < 1e-10


@pytest.mark.parametrize("name", list(cases.CASES))
def test_structures_are_hermitian(name):
    ml, kw = cases.build(name)
    structure = ml.harmonic_structure(kw["order"])
    assert structure.hermitian
    assert np.count_nonzero(structure.is_dc) == 1
    assert np.count_nonzero(structure.half) == (structure.n_keys - 1) // 2


@pytest.mark.parametrize("order,counts", [(3, (19, 605, 427)), (4, (34, 2411, 1341))])
def test_nibr2_structure_counts(order, counts):
    lattices, intensity = cases.nibr2_lattices()
    structure = MultiLattice(lattices, intensity).harmonic_structure(order)
    assert (structure.n_tuples, len(structure.term_value), structure.n_keys) == counts


def test_key_metadata_nibr2():
    lattices, intensity = cases.nibr2_lattices()
    ml = MultiLattice(lattices, intensity)
    structure = ml.harmonic_structure(3)
    q = structure.wavevectors(ml.reciprocal_vectors())
    q_abs = np.hypot(q[:, 0], q[:, 1])
    hopg = structure.key_lattice_mask == 0b001
    first_hopg = hopg & np.isclose(q_abs, 4 * np.pi / (np.sqrt(3) * 2.456))
    assert np.count_nonzero(first_hopg) == 6
    assert np.all(structure.key_min_order[first_hopg] == 1)
    # moire g_H - g_N: shortest HOPG-NiBr2 cross wavevector, second order
    moire = (structure.key_lattice_mask == 0b011)
    shortest = moire & np.isclose(q_abs, q_abs[moire].min())
    assert np.count_nonzero(shortest) == 6
    assert np.all(structure.key_min_order[shortest] == 2)
    np.testing.assert_allclose(q_abs[shortest], 0.861, atol=1e-3)
    # stripe satellites of the NiBr2 Bragg peaks: g_N +- q_s, second order
    satellites = structure.key_lattice_mask == 0b110
    assert np.all(structure.key_min_order[satellites] >= 2)


def test_included_orders_legacy_semantics():
    assert included_orders(3) == [1, 2, 3]
    assert included_orders(3, high_order=False) == [1]
    assert included_orders(3, high_order=1) == [1]            # legacy check is `is True`
    assert included_orders(3, unique_order=True) == [1, 3]
    assert included_orders(3, unique_order=0) == [1, 3]       # legacy check is `is False`
    assert included_orders(1) == [1]


def test_exponent_tuples_still_importable_from_lattices():
    from mylattice.lattices import exponent_tuples
    assert list(exponent_tuples(2, 3)) == [(0, 0, 2), (0, 1, 1), (0, 2, 0), (1, 0, 1), (1, 1, 0), (2, 0, 0)]
    assert exponent_tuples is spectral.exponent_tuples


def test_save_load_round_trip(tmp_path):
    lattices, intensity = cases.snte_nbse2_cdw_lattices()
    structure = MultiLattice(lattices, intensity).harmonic_structure(3)
    path = tmp_path / "structure.npz"
    structure.save(path)
    loaded = HarmonicStructure.load(path)
    for name in ("tuples", "keys", "term_tuple", "term_key", "term_value", "key_min_order",
                 "key_lattice_mask", "is_dc", "half"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(structure, name))
    assert loaded.hermitian == structure.hermitian
    assert loaded.fingerprint() == structure.fingerprint()
    dense = structure.to_dense()
    assert dense.shape == (structure.n_tuples, structure.n_keys)
    np.testing.assert_array_equal(dense[structure.term_tuple, structure.term_key], structure.term_value)


def test_structure_is_cached_and_independent_of_parameters():
    lattices, intensity = cases.nibr2_lattices()
    ml = MultiLattice(lattices, intensity)
    assert ml.harmonic_structure(3) is ml.harmonic_structure(3)
    other = MultiLattice([Lattice2D(lattice_type="honeycomb", a=2.5, alpha=3.0),
                          Lattice2D(lattice_type="triangular", a=3.7, alpha=40.0),
                          Lattice2D(lattice_type="stripe", a=20.0, alpha=10.0)], [1.0, 2.0, 3.0])
    assert other.harmonic_structure(3).fingerprint() == ml.harmonic_structure(3).fingerprint()


def test_peak_table_folds_commensurate_components():
    lattices, intensity = cases.snte_nbse2_cdw_lattices()
    ml = MultiLattice(lattices, intensity)
    spectrum = ml.compute_spectrum(order=3, self_factors=[1.0, 0.8, 0.4], cross_factors=[0.0, 15.0, 5.0],
                                   vacuum_decay=False)
    table = spectrum.peak_table(min_rel_amplitude=0.0)
    assert np.all(table["q_abs"] > 1e-6)                        # q ~ 0 combinations fold onto DC
    assert len(np.unique(np.round(table["q"], 6), axis=0)) == len(table["q"])
    assert np.all(np.diff(table["amplitude"]) <= 0)
    # the strongest peak is a SnTe Bragg peak (amplitude ~ A = 1 at first order)
    assert table["order"][0] == 1 and table["lattice_mask"][0] == 0b001
