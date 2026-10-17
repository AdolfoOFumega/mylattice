"""Exact sparse harmonic spectrum of a MultiLattice density, and the vacuum decay.

The density of mylattice (Eqs. 3-7 of the paper),

    phi_l(r) = (A_l / 2) sum_G sum_tau exp[i G.(r - tau)]
    rho(r)   = s_1 sum_l phi_l + sum_n [ s_n sum_l phi_l^n + c_n sum_cross prod_l phi_l^m_l ],

is a finite sum of plane waves exp(i q.r). Every wavevector q = sum G is an integer
combination of the reciprocal vectors of the primary lattices, so each component is
labelled exactly by an integer key (N_1, ..., N_L), N_l = (n1, n2) in the reciprocal
basis (b1, b2) of lattice l. This module enumerates those components without any
sampling grid. A |q|-dependent factor -- the vacuum decay of the tunnelling current,
or an exact Gaussian blur -- can then be applied to the true wavevector of every
harmonic, including the ones above the Nyquist frequency of the image (which alias
when the density is sampled, exactly as in the real-space product calculation).

The work is split in two:

* HarmonicStructure: everything that does not depend on lattice constants, angles,
  amplitudes, self/cross factors or translations (integer keys, which exponent
  tuples produce them, and the products of basis structure factors). It is built
  once per stack of lattice types and maximum order.
* For a given parameter set: weights w_t of the exponent tuples, coefficients
  c_key = sum_t w_t K_{t,key}, wavevectors q_key, damping D(|q_key|), and an exact
  synthesis on the grid (Spectrum).

The structure is stored as plain numpy arrays so that a batched (torch) simulator can
evaluate many parameter sets without re-enumerating the harmonics:

    q[b]    = einsum("klj,bljd->bkd", keys.reshape(K, L, 2), recip[b])
    c[b]    = (w[b] @ structure.to_dense()) * exp(-2i pi sum_l N_l.f_l[b]) * D(|q[b]|)
    rho[b]  = c0 + 2 Re( (exp(i qy y) c) @ exp(i qx x) )      over the Hermitian half
"""
import hashlib
from itertools import product

import math

import numpy as np

KAPPA_PER_SQRT_EV = 0.5123167   # sqrt(2 m_e e)/hbar in 1/(Angstrom sqrt(eV))


# --- Physics: vacuum decay and blur ---

def decay_constant(work_function=4.5):
    """
    Vacuum decay constant kappa of a wavefunction at the Fermi level.

    Parameters
    ----------
    work_function : float
        Effective tunnelling barrier height in eV.

    Returns
    -------
    kappa : float
        kappa = sqrt(2 m phi) / hbar in 1/Angstrom (1.087 1/Angstrom for 4.5 eV).
    """
    if work_function <= 0:
        raise ValueError("work_function must be positive (eV).")
    return KAPPA_PER_SQRT_EV * np.sqrt(work_function)


def vacuum_decay_factor(q, z_tip, kappa=None, work_function=4.5):
    """
    Tersoff-Hamann attenuation of the Fourier components of the LDOS at the tip.

    A component of wavevector q of the surface LDOS decays into vacuum as
    exp(-z sqrt(4 kappa^2 + q^2)); relative to the q = 0 component this is

        D(q) = exp(-z (sqrt(4 kappa^2 + q^2) - 2 kappa)),

    evaluated here in the numerically stable form exp(-z q^2 / (sqrt(4 kappa^2 + q^2) + 2 kappa)).

    Notes
    -----
    * z is an effective distance (to the centre of curvature of an s-wave tip). The
      expression is the slowest-decaying channel, so it is an upper bound of the decay.
    * For small q, D ~ exp(-z q^2 / (4 kappa)): a Gaussian blur with
      sigma_eff = sqrt(z / (2 kappa)) (1.0 Angstrom for z = 2 Angstrom). It overlaps
      with the pixel Gaussian smearing of get_density, so that smearing should be
      reduced or switched off when the vacuum decay is used.

    Parameters
    ----------
    q : float or array
        Modulus of the wavevector in 1/Angstrom.
    z_tip : float
        Effective tip-sample distance in Angstrom (z_tip = 0 gives D = 1).
    kappa : float, optional
        Wavefunction decay constant in 1/Angstrom. Overrides work_function.
    work_function : float
        Barrier height in eV used when kappa is None.

    Returns
    -------
    D : float or array
        Attenuation factor, D(0) = 1, decreasing with |q| and with z_tip.
    """
    if z_tip is None:
        raise ValueError("The vacuum decay needs the tip-sample distance z_tip (Angstrom).")
    if z_tip < 0:
        raise ValueError("z_tip must be >= 0 (Angstrom).")
    if kappa is None:
        kappa = decay_constant(work_function)
    if kappa <= 0:
        raise ValueError("kappa must be positive (1/Angstrom).")
    q2 = np.square(np.asarray(q, dtype=float))
    return np.exp(-z_tip * q2 / (np.sqrt(4.0 * kappa**2 + q2) + 2.0 * kappa))


def gaussian_blur_factor(q, sigma):
    """Fourier transform of a real-space Gaussian blur of width sigma (Angstrom): exp(-sigma^2 q^2 / 2)."""
    q = np.asarray(q, dtype=float)
    return np.exp(-0.5 * sigma**2 * q**2)


# --- Orders and exponent tuples (legacy semantics of get_density) ---

def exponential_coefficients(beta, gamma, order):
    """
    Self and cross factors of orders 1..order of the exponential law (use with cross_weights='multinomial').

    With F(x) = (exp(beta x) - 1) / beta = sum_n beta^(n-1) / n! x^n, the density
    rho = gamma F(sum_l phi_l) + (1 - gamma) sum_l F(phi_l) has the self factors s_n = beta^(n-1) / n! and the
    cross products prod_l phi_l^m_l weighted by gamma beta^(n-1) / prod_l m_l!, i.e. cross factors
    c_n = gamma beta^(n-1) / n! times the multinomial weights n! / prod_l m_l!.

    Returns
    -------
    self_factors, cross_factors : lists of length order (s_1 = 1, c_1 = 0)
    """
    self_factors = [beta ** (n - 1) / math.factorial(n) for n in range(1, order + 1)]
    cross_factors = [0.0] + [gamma * beta ** (n - 1) / math.factorial(n) for n in range(2, order + 1)]
    return self_factors, cross_factors


def exponent_tuples(n, n_lattices):
    """
    Generate all exponent tuples (a1, a2, ..., aN)
    such that a1 + a2 + ... + aN = n.
    """
    for exps in product(range(n + 1), repeat=n_lattices):
        if sum(exps) == n:
            yield exps


def included_orders(order, high_order=True, unique_order=False):
    """Orders summed by get_density: always 1, plus 2..order (or only `order` if unique_order)."""
    orders = [1]
    if high_order is True and order >= 2:
        if unique_order is False:
            orders += list(range(2, order + 1))
        else:
            orders += [order]
    return orders


# --- Integer description of a lattice ---

def reciprocal_indices(lattice, tol=1e-6):
    """
    Integer coordinates (n1, n2) of the reciprocal_neighbors of a lattice, G = n1 b1 + n2 b2.

    Raises
    ------
    ValueError
        If a stored wavevector is not a reciprocal lattice vector of (a1, a2).
    """
    G = np.array(lattice.reciprocal_neighbors, dtype=float).reshape(-1, 2)
    A = np.array([lattice.a1, lattice.a2], dtype=float)
    n_float = G @ A.T / (2.0 * np.pi)     # b_i . a_j = 2 pi delta_ij
    n = np.rint(n_float).astype(np.int64)
    if G.size and np.max(np.abs(n_float - n)) > tol:
        raise ValueError(
            "reciprocal_neighbors contains vectors that are not reciprocal lattice vectors of "
            "(a1, a2); the exact harmonic spectrum cannot be built. Use vacuum_decay=False "
            "(method='realspace') for this lattice."
        )
    return n


def fractional_basis(lattice):
    """Basis positions tau = f1 a1 + f2 a2 of a lattice in fractional coordinates (n_basis, 2)."""
    B = np.array([lattice.b1, lattice.b2], dtype=float)
    tau = np.array(lattice.basis, dtype=float).reshape(-1, 2)
    return tau @ B.T / (2.0 * np.pi)


def cartesian_to_fractional(lattice, shift):
    """Fractional coordinates of a Cartesian translation (Angstrom) of a lattice."""
    B = np.array([lattice.b1, lattice.b2], dtype=float)
    return B @ np.asarray(shift, dtype=float) / (2.0 * np.pi)


def structure_factors(indices, frac_basis):
    """Basis structure factors S(n) = sum_tau exp(-2 pi i n.f_tau) for integer indices (M, 2)."""
    phase = -2.0 * np.pi * (np.asarray(indices, dtype=float) @ np.asarray(frac_basis, dtype=float).T)
    return np.exp(1j * phase).sum(axis=1)


# --- Sparse polynomial algebra on integer keys ---

def merge_duplicates(keys, values):
    """Sum the complex values of identical integer keys. Returns (unique_keys, summed_values)."""
    keys = np.asarray(keys, dtype=np.int64)
    if len(keys) == 0:
        return keys, np.asarray(values, dtype=complex)
    uniq, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    real = np.bincount(inverse, weights=np.real(values), minlength=len(uniq))
    imag = np.bincount(inverse, weights=np.imag(values), minlength=len(uniq))
    return uniq, real + 1j * imag


def sparse_convolve(keys_a, values_a, keys_b, values_b):
    """Product of two sparse plane-wave sums (keys add, coefficients multiply)."""
    d = keys_a.shape[1]
    keys = (keys_a[:, None, :] + keys_b[None, :, :]).reshape(-1, d)
    values = (values_a[:, None] * values_b[None, :]).reshape(-1)
    return merge_duplicates(keys, values)


def _drop_small(keys, values, zero_tol):
    if len(values) == 0:
        return keys, values
    keep = np.abs(values) > zero_tol * np.max(np.abs(values))
    return keys[keep], values[keep]


def sparse_powers(indices, values, max_power, zero_tol=1e-13):
    """
    Powers P^(m), m = 0..max_power, of a sparse plane-wave sum sum_n values[n] exp(i G(n).r).

    Returns a list of (keys (M_m, 2), values (M_m,)). P^(0) is the constant 1.
    Coefficients cancelled to |P| < zero_tol * max|P| (structural cancellations) are dropped.
    """
    indices = np.asarray(indices, dtype=np.int64).reshape(-1, 2)
    values = np.asarray(values, dtype=complex)
    powers = [(np.zeros((1, 2), dtype=np.int64), np.ones(1, dtype=complex))]
    for _ in range(max_power):
        keys, vals = sparse_convolve(powers[-1][0], powers[-1][1], indices, values)
        powers.append(_drop_small(keys, vals, zero_tol))
    return powers


def half_space_masks(keys):
    """
    DC and Hermitian half-space masks of integer keys.

    A key belongs to the half space when its first nonzero integer is positive. The
    choice uses the integer key, never the float wavevector: in commensurate stacks
    (e.g. NbSe2 and its 3x3 CDW) different keys can give |q| ~ 1e-16.
    """
    keys = np.asarray(keys, dtype=np.int64)
    nonzero = keys != 0
    has = nonzero.any(axis=1)
    first = np.argmax(nonzero, axis=1)
    half = has & (keys[np.arange(len(keys)), first] > 0)
    return ~has, half


def synthesize(q, coef, x, y, half=None, is_dc=None, chunk_rows=256, single_precision=False):
    """
    Exact real field sum_k coef_k exp(i q_k.r) on the grid (x, y).

    Parameters
    ----------
    q : array (K, 2)
        Wavevectors (1/Angstrom).
    coef : array (K,)
        Complex coefficients.
    x, y : arrays
        Grid coordinates (Angstrom); out[j, i] is the field at (x[i], y[j]).
    half, is_dc : bool arrays (K,), optional
        Hermitian half-space and DC masks. When given, coef must be Hermitian
        (coef(-key) = conj(coef(key))) and only half the keys are synthesized:
        rho = c0 + 2 Re(sum_half ...). Otherwise the full complex sum is taken and
        its real part returned.
    chunk_rows : int
        Number of grid rows synthesized at once (memory control).
    single_precision : bool
        Use complex64 for the synthesis (faster on very large grids, ~1e-6 accuracy).

    Returns
    -------
    rho : array (len(y), len(x))
    """
    q = np.asarray(q, dtype=float).reshape(-1, 2)
    coef = np.asarray(coef, dtype=complex)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if half is not None:
        c0 = float(np.sum(np.real(coef[is_dc]))) if is_dc is not None else 0.0
        sel = half & (coef != 0)
        factor = 2.0
    else:
        c0 = 0.0
        sel = coef != 0
        factor = 1.0
    return _synthesize_terms(q[sel], coef[sel], x, y, c0, factor, chunk_rows, single_precision)


def _plane_waves(phase, single_precision):
    """exp(i phase); in single precision the phase is reduced modulo 2 pi in float64 before cos/sin in float32."""
    if not single_precision:
        return np.exp(1j * phase)
    p = np.mod(phase, 2 * np.pi).astype(np.float32)
    out = np.empty(p.shape, dtype=np.complex64)
    out.real = np.cos(p)
    out.imag = np.sin(p)
    return out


def _synthesize_terms(qs, cs, x, y, c0, factor, chunk_rows=256, single_precision=False):
    """c0 + factor * Re(sum_k cs_k exp(i qs_k.r)) on the grid (x, y) (separable matrix product)."""
    out = np.full((len(y), len(x)), c0)
    if len(cs) == 0:
        return out
    ctype = np.complex64 if single_precision else np.complex128
    ex_t = _plane_waves(np.outer(qs[:, 0], x), single_precision)                      # (K, Nx)
    cs = cs.astype(ctype)
    for start in range(0, len(y), chunk_rows):
        yy = y[start:start + chunk_rows]
        ey = _plane_waves(np.outer(yy, qs[:, 1]), single_precision) * cs[None, :]      # (ny, K)
        out[start:start + len(yy)] += factor * np.real(ey @ ex_t)
    return out


def merge_wavevectors(q, coef, q_tol=1e-9):
    """
    Sum the coefficients of components with the same wavevector (commensurate lattices, e.g. a CDW and its parent,
    put several integer keys on one q). The synthesized field is unchanged; it only has fewer terms.
    """
    if len(coef) < 2:
        return q, coef
    bins = np.rint(np.asarray(q) / q_tol).astype(np.int64)
    uniq, first, inverse = np.unique(bins, axis=0, return_index=True, return_inverse=True)
    if len(uniq) == len(coef):
        return q, coef
    inverse = inverse.reshape(-1)
    n = len(uniq)
    merged = (np.bincount(inverse, weights=coef.real, minlength=n)
              + 1j * np.bincount(inverse, weights=coef.imag, minlength=n))
    return np.asarray(q)[first], merged


# --- Parameter-independent structure ---

class HarmonicStructure:
    """
    Parameter-independent sparse structure of the harmonics of a lattice stack.

    Built from the integer index sets of the first-order wavevectors of each lattice
    and the fractional coordinates of their bases. It does not depend on lattice
    constants, rotation angles, amplitudes, self/cross factors or translations, so it
    can be reused (and batched) for any of those parameters.

    Attributes
    ----------
    n_lattices, max_order : int
    tuples : int array (T, L)
        Exponent tuples (m_1..m_L) of orders 1..max_order, in the order of exponent_tuples.
    tuple_order : int array (T,)
    tuple_is_self : bool array (T,)
        True when a single lattice is active (self term), False for cross terms.
    keys : int array (K, 2L)
        Composite integer keys (n1, n2 of lattice 1, ..., n1, n2 of lattice L), sorted.
    term_tuple, term_key : int arrays (nnz,)
    term_value : complex array (nnz,)
        Sparse (COO) matrix K_{t,key} = prod_l P_l^(m_l)(N_l) of products of structure factors.
    key_min_order : int array (K,)
        Lowest order producing each key (0 for the DC key).
    key_lattice_mask : int array (K,)
        Bit l is set when lattice l contributes a nonzero N_l to the key.
    is_dc, half : bool arrays (K,)
        DC key and Hermitian half space (first nonzero integer > 0).
    hermitian : bool
        True when the key set is closed under negation with K(-key) = conj(K(key)).
    """

    def __init__(self, index_sets, frac_bases, max_order, zero_tol=1e-13):
        self.n_lattices = len(index_sets)
        self.max_order = int(max_order)
        self.index_sets = [np.asarray(n, dtype=np.int64).reshape(-1, 2) for n in index_sets]
        self.frac_bases = [np.asarray(f, dtype=float).reshape(-1, 2) for f in frac_bases]
        L = self.n_lattices

        powers = []
        for indices, frac in zip(self.index_sets, self.frac_bases):
            S = structure_factors(indices, frac)
            indices, S = _drop_small(indices, S, zero_tol)    # basis extinctions
            powers.append(sparse_powers(indices, S, self.max_order, zero_tol))

        tuples = [t for n in range(1, self.max_order + 1) for t in exponent_tuples(n, L)]
        self.tuples = np.array(tuples, dtype=np.int64).reshape(-1, L)
        self.tuple_order = self.tuples.sum(axis=1)
        self.tuple_is_self = (self.tuples > 0).sum(axis=1) == 1

        all_keys, all_values, all_tuples = [], [], []
        for t_index, t in enumerate(self.tuples):
            supports = [powers[l][t[l]] for l in range(L)]
            grids = np.meshgrid(*[np.arange(len(s[1])) for s in supports], indexing="ij")
            picks = [g.ravel() for g in grids]
            keys = np.hstack([supports[l][0][picks[l]] for l in range(L)])
            values = np.prod([supports[l][1][picks[l]] for l in range(L)], axis=0)
            all_keys.append(keys)
            all_values.append(values)
            all_tuples.append(np.full(len(values), t_index, dtype=np.int64))

        # Within one tuple the keys are a Cartesian product of unique supports, so the
        # (tuple, key) pairs are unique and the COO entries need no merging.
        keys, term_key = np.unique(np.vstack(all_keys), axis=0, return_inverse=True)
        self.keys = keys
        self.term_key = term_key.reshape(-1)
        self.term_tuple = np.concatenate(all_tuples)
        self.term_value = np.concatenate(all_values)
        self._set_derived()

    def _set_derived(self):
        K = len(self.keys)
        L = self.n_lattices
        self.is_dc, self.half = half_space_masks(self.keys)
        min_order = np.full(K, self.max_order + 1, dtype=np.int64)
        np.minimum.at(min_order, self.term_key, self.tuple_order[self.term_tuple])
        min_order[self.is_dc] = 0
        self.key_min_order = min_order
        blocks = self.keys.reshape(K, L, 2)
        active = np.any(blocks != 0, axis=2)
        self.key_lattice_mask = (active * (1 << np.arange(L))).sum(axis=1).astype(np.int64)
        dense = self.to_dense()
        self.hermitian = bool(np.array_equal(self.keys[::-1], -self.keys)
                              and np.allclose(dense[:, ::-1], np.conj(dense), rtol=1e-12, atol=1e-12))

    @classmethod
    def from_lattices(cls, lattices, max_order, index_sets=None, zero_tol=1e-13):
        """
        Build the structure of a stack of Lattice2D objects.

        Parameters
        ----------
        lattices : list of Lattice2D
        max_order : int
        index_sets : list of int arrays (M_l, 2), optional
            First-order integer indices of each lattice. Defaults to the indices of
            the lattices' reciprocal_neighbors. Fixing them keeps the structure
            unchanged when lattice parameters vary (e.g. rectangular a ~ b).
        """
        if index_sets is None:
            index_sets = [reciprocal_indices(lattice) for lattice in lattices]
        frac_bases = [fractional_basis(lattice) for lattice in lattices]
        return cls(index_sets, frac_bases, max_order, zero_tol=zero_tol)

    @property
    def n_keys(self):
        return len(self.keys)

    @property
    def n_tuples(self):
        return len(self.tuples)

    def multinomial(self):
        """
        Multinomial weight n! / prod_l m_l! of every cross tuple (1 for self and first-order tuples).

        These are the weights of the products prod_l phi_l^m_l in the expansion of (sum_l phi_l)^n, i.e. of a
        nonlinearity of the total field (cross_weights='multinomial').
        """
        out = np.ones(self.n_tuples)
        for t_index, (t, n) in enumerate(zip(self.tuples, self.tuple_order)):
            if n > 1 and not self.tuple_is_self[t_index]:
                out[t_index] = math.factorial(int(n)) / np.prod([math.factorial(int(m)) for m in t])
        return out

    def tuple_weights(self, intensity, self_factors, cross_factors, orders=None, cross_weights="uniform"):
        """
        Weights w_t = f_t prod_l (A_l / 2)^m_l of the exponent tuples.

        f_t is self_factors[0] at first order, self_factors[n-1] for self terms and
        cross_factors[n-1] for cross terms of order n. Tuples of orders not listed in
        `orders` get zero weight. cross_weights='multinomial' multiplies every cross tuple by
        n! / prod_l m_l! (see multinomial); 'uniform' (default) is Eq. (7) of the paper.
        """
        if cross_weights not in ("uniform", "multinomial"):
            raise ValueError(f"cross_weights must be 'uniform' or 'multinomial', not {cross_weights!r}")
        amplitudes = 0.5 * np.asarray(intensity, dtype=float)
        weights = np.zeros(self.n_tuples)
        for t_index, (t, n) in enumerate(zip(self.tuples, self.tuple_order)):
            if orders is not None and n not in orders:
                continue
            if n == 1 or self.tuple_is_self[t_index]:
                factor = self_factors[n - 1]
            else:
                factor = cross_factors[n - 1]
            weights[t_index] = factor * np.prod(amplitudes ** t)
        if cross_weights == "multinomial":
            weights = weights * self.multinomial()
        return weights

    def coefficients(self, weights, frac_shifts=None):
        """
        Complex coefficients c_key = sum_t w_t K_{t,key}, times exp(-2 pi i sum_l N_l.f_l).

        Parameters
        ----------
        weights : array (T,)
        frac_shifts : array (L, 2), optional
            Translation of each lattice in its own fractional coordinates.
        """
        w = np.asarray(weights, dtype=float)[self.term_tuple] * self.term_value
        coef = (np.bincount(self.term_key, weights=w.real, minlength=self.n_keys)
                + 1j * np.bincount(self.term_key, weights=w.imag, minlength=self.n_keys))
        if frac_shifts is not None:
            f = np.asarray(frac_shifts, dtype=float).reshape(self.n_lattices * 2)
            coef = coef * np.exp(-2j * np.pi * (self.keys @ f))
        return coef

    def wavevectors(self, recip):
        """
        Wavevectors q_key (K, 2) for reciprocal vectors recip (L, 2, 2), recip[l, j] = b_j of lattice l.
        """
        recip = np.asarray(recip, dtype=float).reshape(self.n_lattices, 2, 2)
        return np.einsum("klj,ljd->kd", self.keys.reshape(-1, self.n_lattices, 2).astype(float), recip)

    def effective_orders(self, weights):
        """Lowest order with a nonzero weight contributing to each key (0 for DC or unused keys)."""
        active = np.asarray(weights)[self.term_tuple] != 0
        orders = np.full(self.n_keys, self.max_order + 1, dtype=np.int64)
        np.minimum.at(orders, self.term_key[active], self.tuple_order[self.term_tuple[active]])
        orders[orders > self.max_order] = 0
        orders[self.is_dc] = 0
        return orders

    def projected(self):
        """
        Copy in which every order contributes only the harmonics that first appear at that order.

        In the full model a product of order n also adds to wavevectors already present at lower
        orders (phi^3 adds to the Bragg peaks, phi_I^2 phi_II to the moire peaks), which couples
        the coefficients of different orders. Here the (tuple, key) terms with
        tuple_order > key_min_order are dropped, so that each peak family depends on one order only.
        """
        keep = self.tuple_order[self.term_tuple] == self.key_min_order[self.term_key]
        obj = self.__class__.__new__(self.__class__)
        obj.__dict__.update(self.__dict__)
        obj.term_tuple = self.term_tuple[keep]
        obj.term_key = self.term_key[keep]
        obj.term_value = self.term_value[keep]
        obj._set_derived()
        return obj

    def to_dense(self):
        """Dense (T, K) complex matrix K_{t,key}."""
        dense = np.zeros((self.n_tuples, self.n_keys), dtype=complex)
        dense[self.term_tuple, self.term_key] = self.term_value
        return dense

    def fingerprint(self):
        """Short hash of the structure (stored with ML checkpoints to detect mismatches)."""
        h = hashlib.sha256()
        # values rounded (float noise depends on a, alpha); "+ 0.0" turns -0.0 into 0.0
        values = np.concatenate([np.round(self.term_value.real, 8) + 0.0,
                                 np.round(self.term_value.imag, 8) + 0.0])
        for array in (self.tuples, self.keys, self.term_tuple, self.term_key, values):
            h.update(np.ascontiguousarray(array).tobytes())
        return h.hexdigest()[:16]

    def to_dict(self):
        """Plain-array representation (see save)."""
        return {
            "n_lattices": np.array(self.n_lattices), "max_order": np.array(self.max_order),
            "tuples": self.tuples, "keys": self.keys,
            "term_tuple": self.term_tuple, "term_key": self.term_key, "term_value": self.term_value,
            "index_sets": np.vstack(self.index_sets),
            "index_counts": np.array([len(n) for n in self.index_sets]),
            "frac_bases": np.vstack(self.frac_bases),
            "frac_counts": np.array([len(f) for f in self.frac_bases]),
        }

    def save(self, path):
        """Save to a compressed .npz file (no pickling)."""
        np.savez_compressed(path, **self.to_dict())

    @classmethod
    def load(cls, path):
        """Load a structure written by save."""
        with np.load(path, allow_pickle=False) as data:
            obj = cls.__new__(cls)
            obj.n_lattices = int(data["n_lattices"])
            obj.max_order = int(data["max_order"])
            obj.tuples = data["tuples"]
            obj.tuple_order = obj.tuples.sum(axis=1)
            obj.tuple_is_self = (obj.tuples > 0).sum(axis=1) == 1
            obj.keys = data["keys"]
            obj.term_tuple = data["term_tuple"]
            obj.term_key = data["term_key"]
            obj.term_value = data["term_value"]
            obj.index_sets = np.split(data["index_sets"], np.cumsum(data["index_counts"])[:-1])
            obj.frac_bases = np.split(data["frac_bases"], np.cumsum(data["frac_counts"])[:-1])
        obj._set_derived()
        return obj


# --- Evaluated spectrum of one parameter set ---

class Spectrum:
    """
    Harmonic components of one MultiLattice density (before real-space normalization).

    Attributes
    ----------
    keys : int array (K, 2L)
    q : array (K, 2)
        Wavevectors in 1/Angstrom.
    coef : complex array (K,)
        Coefficients including the damping (vacuum decay, spectral blur).
    coef_bare : complex array (K,)
        Coefficients without damping.
    damping : array (K,)
    order : int array (K,)
        Lowest order contributing to each component (0 for DC).
    lattice_mask : int array (K,)
        Bit l set when lattice l takes part in the component.
    is_dc, half : bool arrays (K,)
    hermitian : bool
    """

    def __init__(self, keys, q, coef, coef_bare, damping, order, lattice_mask, is_dc, half, hermitian):
        self.keys = keys
        self.q = q
        self.coef = coef
        self.coef_bare = coef_bare
        self.damping = damping
        self.order = order
        self.lattice_mask = lattice_mask
        self.is_dc = is_dc
        self.half = half
        self.hermitian = hermitian

    @property
    def q_abs(self):
        return np.hypot(self.q[:, 0], self.q[:, 1])

    def evaluate(self, x, y, prune_tol=0.0, chunk_rows=256, single_precision=False, merge=False):
        """
        Unnormalized density on the grid (x, y); out[j, i] at (x[i], y[j]).

        Parameters
        ----------
        prune_tol : float
            Drop components with |coef| < prune_tol * max non-DC |coef|. 0 keeps every
            nonzero component (exact). The error of the unnormalized field is at most
            2 * sum of the dropped |coef|.
        single_precision : bool
            Synthesize in complex64 (faster, ~1e-6 relative accuracy; for previews).
        merge : bool
            Sum the components that fall on the same wavevector before the synthesis (same field, fewer terms;
            faster for commensurate superstructures such as CDWs).
        """
        coef = self.coef
        if prune_tol > 0:
            amplitude = np.abs(coef)
            reference = np.max(amplitude[~self.is_dc], initial=0.0)
            coef = np.where(amplitude >= prune_tol * reference, coef, 0.0)
        if not merge:
            if self.hermitian:
                return synthesize(self.q, coef, x, y, half=self.half, is_dc=self.is_dc,
                                  chunk_rows=chunk_rows, single_precision=single_precision)
            return synthesize(self.q, coef, x, y, chunk_rows=chunk_rows, single_precision=single_precision)
        if self.hermitian:
            c0 = float(np.sum(np.real(coef[self.is_dc])))
            sel, factor = self.half & (coef != 0), 2.0
        else:
            c0, sel, factor = 0.0, coef != 0, 1.0
        q, c = merge_wavevectors(self.q[sel], coef[sel])
        return _synthesize_terms(q, c, np.asarray(x, dtype=float), np.asarray(y, dtype=float), c0, factor,
                                 chunk_rows, single_precision)

    def peak_table(self, min_rel_amplitude=1e-3, q_tol=1e-6):
        """
        Distinct Fourier peaks of the density (DC excluded), strongest first.

        Components landing on the same wavevector (commensurate lattices) are merged;
        each peak is reported once for the pair (q, -q), with the real-space amplitude
        2 |c| of its cosine.

        Returns
        -------
        table : dict of arrays
            'q' (P, 2), 'q_abs', 'amplitude', 'order' (lowest order), 'lattice_mask'
            (OR of the contributing keys), 'origin_mask' (lattices of the lowest-order, then strongest,
            contribution) and 'damping'.
        """
        sel = ~self.is_dc & (self.coef != 0)
        q = self.q[sel].copy()
        coef = self.coef[sel].copy()
        order = self.order[sel]
        mask = self.lattice_mask[sel]
        damping = self.damping[sel]

        # canonical half plane in q (conjugate the coefficient when flipping)
        flip = (q[:, 0] < -q_tol) | ((np.abs(q[:, 0]) <= q_tol) & (q[:, 1] < 0))
        q[flip] *= -1
        coef[flip] = np.conj(coef[flip])
        bins = np.rint(q / q_tol).astype(np.int64)
        keep = np.any(bins != 0, axis=1)                    # components folding onto DC
        q, coef, order, mask, damping, bins = q[keep], coef[keep], order[keep], mask[keep], damping[keep], bins[keep]
        empty = {"q": np.zeros((0, 2)), "q_abs": np.zeros(0), "amplitude": np.zeros(0),
                 "order": np.zeros(0, dtype=np.int64), "lattice_mask": np.zeros(0, dtype=np.int64),
                 "origin_mask": np.zeros(0, dtype=np.int64), "damping": np.zeros(0)}
        if len(coef) == 0:
            return empty

        uniq, inverse = np.unique(bins, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        n = len(uniq)
        merged = (np.bincount(inverse, weights=coef.real, minlength=n)
                  + 1j * np.bincount(inverse, weights=coef.imag, minlength=n))
        # Re(c1 e^{iqr} + c2 e^{-iqr}) = |c1 + conj(c2)| cos(...): after folding -q onto q
        # (with conjugation) |merged| is the real-space amplitude (2|c| for Hermitian pairs)
        amplitude = np.abs(merged)
        q_peak = np.zeros((n, 2))
        np.add.at(q_peak, inverse, q)
        q_peak /= np.bincount(inverse, minlength=n)[:, None]
        min_order = np.full(n, np.iinfo(np.int64).max)
        np.minimum.at(min_order, inverse, order)
        lattice_mask = np.zeros(n, dtype=np.int64)
        np.bitwise_or.at(lattice_mask, inverse, mask)
        # the origin of a peak: the lattices of its lowest-order (then strongest) component, as in HarmonicTable
        # (commensurate lattices put other combinations on the same wavevector, e.g. cross terms of a CDW with its
        # parent on every peak of the CDW)
        rank = np.lexsort((-np.abs(coef), order, inverse))
        first = np.ones(len(rank), dtype=bool)
        first[1:] = inverse[rank][1:] != inverse[rank][:-1]
        origin_mask = np.zeros(n, dtype=np.int64)
        origin_mask[inverse[rank][first]] = mask[rank][first]
        damp = np.zeros(n)
        np.maximum.at(damp, inverse, damping)

        if amplitude.max() <= 0:
            return empty
        sel = amplitude >= min_rel_amplitude * amplitude.max()
        idx = np.argsort(-amplitude[sel], kind="stable")
        q_peak = q_peak[sel][idx]
        return {"q": q_peak, "q_abs": np.hypot(q_peak[:, 0], q_peak[:, 1]),
                "amplitude": amplitude[sel][idx], "order": min_order[sel][idx],
                "lattice_mask": lattice_mask[sel][idx], "origin_mask": origin_mask[sel][idx],
                "damping": damp[sel][idx]}
