import threading
from collections import OrderedDict

import numpy as np
from scipy.ndimage import gaussian_filter
from . import windows_fft
from .spectral import (HarmonicStructure, Spectrum, exponent_tuples, included_orders,
                       reciprocal_indices, fractional_basis, vacuum_decay_factor,
                       gaussian_blur_factor)


class _LazyPyplot:
    """matplotlib.pyplot imported on first use, so that importing mylattice does not pick a backend."""

    def __getattr__(self, name):
        import matplotlib.pyplot as pyplot
        return getattr(pyplot, name)


plt = _LazyPyplot()





class Lattice2D:
    def __init__(self, lattice_type="none", a=1.0, b=None, alpha=0.0,
                 a1=None, a2=None, basis=None,
                 num_shells=1, max_index=3, shell_tolerance=1e-6):
        """
        Initialize a 2D lattice object with rotation and reciprocal neighbors.
        
        Parameters
        ----------
        lattice_type : str
            'square', 'triangular', 'honeycomb', or 'none' (user-defined).
        a ,b : float
            Lattice parameter for preset types.
        alpha : float
            Rotation angle in degrees.
        a1, a2 : array-like
            Real-space primitive vectors (used when lattice_type='none').
        basis : list of array-like
            Basis vectors in real space.
        num_shells : int
            How many reciprocal shells to precompute and store.
        max_index : int
            Max |n1|, |n2| used when searching for G = n1*b1 + n2*b2.
        shell_tolerance : float
            Relative tolerance for grouping |G| into shells.
        """
        # Safe defaults for custom lattice
        if b is None:
            b = a
        if a1 is None:
            a1 = [1.0, 0.0]
        if a2 is None:
            a2 = [0.0, 1.0]
        if basis is None:
            basis = [[0.0, 0.0]]        
        
        self.lattice_type = lattice_type.lower()
        self.a = a
        self.b = b
        self.alpha = np.radians(alpha)
        self.num_shells = num_shells
        self.max_index = max_index
        self.shell_tolerance = shell_tolerance
        


        # Define real-space lattice vectors and basis
        if self.lattice_type == "square":
            a1 = np.array([a, 0.0], dtype=float)
            a2 = np.array([0.0, a], dtype=float)
            if basis is None:
               basis = [np.array([0.0, 0.0], dtype=float)]
            else:
               basis = [np.array(ba, dtype=float) for ba in basis]

        elif self.lattice_type == "triangular":
            a1 = np.array([a, 0.0], dtype=float)
            a2 = np.array([-a / 2.0, (np.sqrt(3) / 2.0) * a], dtype=float)
            if basis is None:
               basis = [np.array([0.0, 0.0], dtype=float)]
            else:
               basis = [np.array(ba, dtype=float) for ba in basis]

        elif self.lattice_type == "honeycomb":
            a1 = np.array([a, 0.0], dtype=float)
            a2 = np.array([-a / 2.0, (np.sqrt(3) / 2.0) * a], dtype=float)
            basis = [
                np.array([0.0, 0.0], dtype=float),
                np.array([a / 2.0, (np.sqrt(3) / 6.0) * a], dtype=float)
            ]
            
        elif self.lattice_type == "honeycomb_r":
            a1 = np.array([-(np.sqrt(3) / 2.0) * a, a / 2.0], dtype=float)
            a2 = np.array([(np.sqrt(3) / 2.0) * a, a / 2.0], dtype=float)
            basis = [
                np.array([0.0 ,0.0], dtype=float),
                np.array([(np.sqrt(3) / 6.0) * a, a / 2.0], dtype=float)
            ]

        elif self.lattice_type == "honeycomb_r2":
            a1 = np.array([a, 0.0], dtype=float)
            a2 = np.array([-a / 2.0, (np.sqrt(3) / 2.0) * a], dtype=float)
            basis = [
                np.array([a / 2.0, (np.sqrt(3) / 6.0) * a], dtype=float),
                np.array([0.0, (2.0*np.sqrt(3) / 6.0) * a], dtype=float)
            ]
                       
        elif self.lattice_type == "stripe":
            a1 = np.array([a, 0.0], dtype=float)
            a2 = np.array([0.0, a/10], dtype=float)
            if basis is None:
               basis = [np.array([0.0, 0.0], dtype=float)]
            else:
               basis = [np.array(ba, dtype=float) for ba in basis]
            self.num_shells=1
            self.max_index=2
            

        elif self.lattice_type == "rectangular":
            a1 = np.array([a, 0.0], dtype=float)
            a2 = np.array([0.0, b], dtype=float)
            if basis is None:
               basis = [np.array([0.0, 0.0], dtype=float)]
            else:
               basis = [np.array(ba, dtype=float) for ba in basis]
            self.num_shells=2
            self.max_index=3

            
        elif self.lattice_type == "none":
            # Use user-provided vectors, ensure proper array types
            a1 = np.array(a1, dtype=float)
            a2 = np.array(a2, dtype=float)
            basis = [np.array(ba, dtype=float) for ba in basis]

        else:
            raise ValueError(
                "Unsupported lattice type! Choose 'square', 'triangular', 'honeycomb', 'stripe', 'rectangular' "
                "or define your own lattice with lattice_type='none'."
            )

        # Rotate real-space vectors
        self.a1 = self.rotate_vector(a1, self.alpha)
        self.a2 = self.rotate_vector(a2, self.alpha)
        self.basis = [self.rotate_vector(ba, self.alpha) for ba in basis]

        # Compute reciprocal lattice vectors
        self.b1, self.b2 = self.reciprocal_lattice(self.a1, self.a2)

        # Compute reciprocal shells
        self.reciprocal_shells = self.get_reciprocal_shells(
            num_shells=self.num_shells,
            max_index=self.max_index,
            shell_tolerance=self.shell_tolerance
        )

        # First shell neighbors (for convenience)
        self.first_shell_neighbors = (
            self.reciprocal_shells[0] if self.reciprocal_shells else []
        )

        # All neighbors up to num_shells: flatten shells
        self.reciprocal_neighbors = [
            G for shell in self.reciprocal_shells for G in shell
        ]

    def rotate_vector(self, v, angle):
        """Rotate a 2D vector by a given angle (radians)."""
        R = np.array([[np.cos(angle), -np.sin(angle)],
                      [np.sin(angle),  np.cos(angle)]],
                     dtype=float)
        v = np.array(v, dtype=float)
        return R @ v

    def reciprocal_lattice(self, a1, a2, tol=1e-12):
        """Compute reciprocal lattice vectors."""
        a1 = np.array(a1, dtype=float)
        a2 = np.array(a2, dtype=float)
        area = a1[0] * a2[1] - a1[1] * a2[0]

        if np.abs(area) < tol:
            raise ValueError(
                "Lattice vectors a1 and a2 are (nearly) collinear; "
                "reciprocal lattice is undefined."
            )

        b1 = (2.0 * np.pi * np.array([a2[1], -a2[0]], dtype=float)) / area
        b2 = (2.0 * np.pi * np.array([-a1[1], a1[0]], dtype=float)) / area
        return b1, b2

    def get_reciprocal_shells(self, num_shells=1, max_index=3, shell_tolerance=1e-6):
        """
        Compute the first `num_shells` shells of reciprocal lattice vectors.

        Each shell is the set of G = n1*b1 + n2*b2 that share (approximately)
        the same |G| (within `shell_tolerance` relative tolerance on |G|^2).
        
        Returns
        -------
        shells : list of lists
            shells[k] is a list of G-vectors (np.array) in the k-th shell (k=0 is shortest).
        """
        candidates = []

        for n1 in range(-max_index, max_index + 1):
            for n2 in range(-max_index, max_index + 1):
                if n1 == 0 and n2 == 0:
                    continue
                G = n1 * self.b1 + n2 * self.b2
                norm2 = float(np.dot(G, G))
                if norm2 == 0.0:
                    continue
                candidates.append((norm2, (n1, n2), G))

        if not candidates:
            return []

        # Sort by |G|^2
        candidates.sort(key=lambda x: x[0])

        shells = []
        used = [False] * len(candidates)

        for i, (norm2_i, (n1_i, n2_i), G_i) in enumerate(candidates):
            if used[i]:
                continue

            current_shell = [G_i]
            used[i] = True
            ref_norm2 = norm2_i

            # Collect all with nearly the same |G|^2
            for j in range(i + 1, len(candidates)):
                if used[j]:
                    continue
                norm2_j, (n1_j, n2_j), G_j = candidates[j]
                if norm2_j - ref_norm2 <= shell_tolerance * ref_norm2:
                    current_shell.append(G_j)
                    used[j] = True
                else:
                    # sorted by norm2, so we can break
                    break

            shells.append(current_shell)

            if len(shells) >= num_shells:
                break

        return shells

    def get_first_reciprocal_neighbors(self, max_index=None, shell_tolerance=None):
        """
        Convenience method: return the first reciprocal shell.
        If max_index or shell_tolerance are given, override stored defaults.
        """
        if max_index is None:
            max_index = self.max_index
        if shell_tolerance is None:
            shell_tolerance = self.shell_tolerance

        shells = self.get_reciprocal_shells(
            num_shells=1,
            max_index=max_index,
            shell_tolerance=shell_tolerance
        )
        return shells[0] if shells else []


def _resolve_factors(order, self_factors, cross_factors):
    """Default self/cross factors and the length checks of get_density."""
    if self_factors is None:
        self_factors = [1.0] + [0.0] * (order - 1)
    if cross_factors is None:
        cross_factors = [0.0] + [1.0] * (order - 1)
    if len(self_factors) < order:
        raise ValueError("self_factors must have at least `order` entries.")
    if len(cross_factors) < order:
        raise ValueError("cross_factors must have at least `order` entries.")
    return self_factors, cross_factors


def _resolve_method(method, vacuum_decay, spectral_sigma, cross_weights="uniform"):
    """Choose between the exact harmonic spectrum and the legacy real-space products."""
    damped = bool(vacuum_decay) or bool(spectral_sigma)
    if method == "auto":
        return "spectral" if (damped or cross_weights != "uniform") else "realspace"
    if method == "realspace":
        if cross_weights != "uniform":
            raise ValueError("cross_weights='multinomial' needs method='spectral' (or 'auto').")
        if damped:
            raise ValueError(
                "vacuum_decay and spectral_sigma act on the exact harmonic spectrum: use "
                "method='spectral' (or 'auto'), or set vacuum_decay=False for the legacy calculation."
            )
        return "realspace"
    if method == "spectral":
        return "spectral"
    raise ValueError(f"Unknown method {method!r}: use 'auto', 'spectral' or 'realspace'.")


def _normalize_minmax(density):
    """Normalize a map to [0, 1] (same two steps as the original get_density)."""
    density = density - np.min(density)
    density = density / np.max(density)
    return density


def _realspace_density(lattices, intensity, X, Y, high_order, order, unique_order,
                       self_factors, cross_factors, frac_shifts=None):
    """Density from real-space products of the plane-wave fields (original algorithm)."""
    density = np.zeros_like(X, dtype=np.complex128)

    # Store one plane-wave field per lattice
    PW_lattices = []

    for i, lattice in enumerate(lattices):
        intensity_factor = intensity[i]
        PW_i = np.zeros_like(X, dtype=np.complex128)

        basis = lattice.basis
        if frac_shifts is not None:
            f1, f2 = np.asarray(frac_shifts, dtype=float).reshape(-1, 2)[i]
            shift = f1 * np.asarray(lattice.a1) + f2 * np.asarray(lattice.a2)
            basis = [np.asarray(ba) + shift for ba in lattice.basis]

        for k in lattice.reciprocal_neighbors:
            for basis_atom in basis:
                PW_i += intensity_factor * 0.5 * np.exp(1j * (k[0] * (X - basis_atom[0])+ k[1] * (Y - basis_atom[1])))

        PW_lattices.append(PW_i)

    # Order 1: independent lattice contributions
    density += self_factors[0] * sum(PW_lattices)

    # Higher-order terms
    if high_order is True and order >= 2:

        if unique_order is False:
            orders_to_include = range(2, order + 1)
        else:
            orders_to_include = [order]

        n_lattices = len(PW_lattices)

        for n in orders_to_include:

            self_term = np.zeros_like(X, dtype=np.complex128)
            cross_term = np.zeros_like(X, dtype=np.complex128)

            for exps in exponent_tuples(n, n_lattices):

                active_lattices = sum(e > 0 for e in exps)

                term = np.ones_like(X, dtype=np.complex128)

                for PW_i, power in zip(PW_lattices, exps):
                    if power > 0:
                        term *= PW_i ** power

                if active_lattices == 1:
                    self_term += term
                else:
                    cross_term += term

            density += self_factors[n - 1] * self_term
            density += cross_factors[n - 1] * cross_term

    density = density.real

    # Normalize density to [0, 1]
    return _normalize_minmax(density)


HARMONIC_MARKERS = {2: "s", 3: "^", 4: "D", 5: "p", 6: "h"}


_STRUCTURE_CACHE = OrderedDict()
_STRUCTURE_CACHE_SIZE = 16
_STRUCTURE_LOCK = threading.Lock()


def _cached_structure(key, index_sets, frac_bases, max_order):
    """HarmonicStructure from a small LRU cache shared by all MultiLattice objects (thread-safe)."""
    with _STRUCTURE_LOCK:
        structure = _STRUCTURE_CACHE.get(key)
        if structure is not None:
            _STRUCTURE_CACHE.move_to_end(key)
            return structure
    structure = HarmonicStructure(index_sets, frac_bases, max_order)       # built outside the lock
    with _STRUCTURE_LOCK:
        _STRUCTURE_CACHE[key] = structure
        while len(_STRUCTURE_CACHE) > _STRUCTURE_CACHE_SIZE:
            _STRUCTURE_CACHE.popitem(last=False)
    return structure


class MultiLattice:
    def __init__(self, lattices, intensity=None):
        """Combine multiple lattices with given intensity factors."""
        self.lattices = lattices
        if intensity is None or len(intensity) == 0:
            intensity = [1.0] * len(lattices)
        self.intensity = intensity
        self.harmonic_components = self.collect_harmonic_components()
        self._structures = {}

    def collect_harmonic_components(self):
        """Collect all first-neighbor wavevectors from each lattice."""
        harmonic_vectors = []
        for lattice in self.lattices:
            harmonic_vectors.append(lattice.reciprocal_neighbors)
        return harmonic_vectors


    def plot_harmonic_components(self):
        """Plot harmonic components in reciprocal space."""
        plt.figure(figsize=(7, 7))
        colors = ['r', 'b', 'g', 'violet', 'orange']
        # Original lattice
        for i, lattice in enumerate(self.lattices):
            color = colors[i % len(colors)]
            for k in lattice.reciprocal_neighbors:
                plt.scatter(k[0], k[1], color=color, s=140, marker='*',label=f'Lattice {i+1}' if k is lattice.reciprocal_neighbors[0] else "")


        plt.axhline(0, color='k', linewidth=0.5)
        plt.axvline(0, color='k', linewidth=0.5)
        plt.xlabel("kx")
        plt.ylabel("ky")
        plt.title("Harmonic Components in Reciprocal Space")
        plt.legend()
        plt.show()

    def reciprocal_vectors(self):
        """Reciprocal bases of the lattices, array (L, 2, 2) with [l, j] = b_j of lattice l."""
        return np.array([[lattice.b1, lattice.b2] for lattice in self.lattices], dtype=float)

    def harmonic_structure(self, max_order):
        """
        Parameter-independent HarmonicStructure of the lattice stack up to max_order.

        Cached (per object and in a small module-level cache shared by all MultiLattice objects): it only changes
        with the lattice types (integer index sets of the reciprocal_neighbors and fractional bases), not with a, b,
        alpha or amplitudes, so rebuilding a stack with new angles or amplitudes reuses it. Treat it as read-only.
        """
        # the order of the first-shell vectors depends on the rotation of the lattice; the structure does not
        # (same keys and terms), so sorted index sets make the cache independent of the angles
        index_sets = [np.asarray(sorted(map(tuple, reciprocal_indices(lattice))), dtype=np.int64).reshape(-1, 2)
                      for lattice in self.lattices]
        frac_bases = [fractional_basis(lattice) for lattice in self.lattices]
        key = (int(max_order),
               tuple(n.shape for n in index_sets),
               tuple(n.tobytes() for n in index_sets),
               tuple(np.round(f, 12).tobytes() for f in frac_bases))
        if key not in self._structures:
            self._structures[key] = _cached_structure(key, index_sets, frac_bases, max_order)
        return self._structures[key]

    def compute_spectrum(self, order=2, high_order=True, unique_order=False, self_factors=None,
                         cross_factors=None, vacuum_decay=True, z_tip=2.0, kappa=None,
                         work_function=4.5, spectral_sigma=None, frac_shifts=None, cross_weights="uniform"):
        """
        Exact list of the Fourier components of the density (see mylattice.spectral).

        Parameters are those of compute_density. Returns a Spectrum whose coefficients
        include the vacuum decay D(|q|) and the spectral blur, evaluated at the true
        wavevector q = sum G of every harmonic.
        """
        self_factors, cross_factors = _resolve_factors(order, self_factors, cross_factors)
        orders = included_orders(order, high_order, unique_order)
        structure = self.harmonic_structure(max(orders))
        weights = structure.tuple_weights(self.intensity, self_factors, cross_factors, orders, cross_weights)
        coef_bare = structure.coefficients(weights, frac_shifts)
        q = structure.wavevectors(self.reciprocal_vectors())
        q_abs = np.hypot(q[:, 0], q[:, 1])
        damping = np.ones(len(q_abs))
        if vacuum_decay:
            damping = damping * vacuum_decay_factor(q_abs, z_tip, kappa=kappa, work_function=work_function)
        if spectral_sigma:
            damping = damping * gaussian_blur_factor(q_abs, spectral_sigma)
        return Spectrum(structure.keys, q, coef_bare * damping, coef_bare, damping,
                        structure.effective_orders(weights), structure.key_lattice_mask,
                        structure.is_dc, structure.half, structure.hermitian)

    def compute_density(self, grid_size=500, scan_area=200, gaussian_smearing=False, sigma=0.5,
                        high_order=True, order=2, unique_order=False, self_factors=None,
                        cross_factors=None, method="auto", vacuum_decay=True, z_tip=2.0, kappa=None,
                        work_function=4.5, spectral_sigma=None, frac_shifts=None, prune_tol=None,
                        return_spectrum=False, cross_weights="uniform"):
        """
        Density map of the multilattice structure, without writing files or plotting.

        Parameters
        ----------
        grid_size : int
            Number of points per side of the square map.
        scan_area : float
            Side of the map in Angstrom; x = y = linspace(-scan_area/2, scan_area/2, grid_size).
        gaussian_smearing : bool
            Apply scipy.ndimage.gaussian_filter to the normalized map (legacy smoothing).
        sigma : float
            Width of that Gaussian filter in pixels.
        high_order, order, unique_order : bool, int, bool
            Orders included: 1, plus 2..order (only `order` if unique_order).
        self_factors, cross_factors : list of float
            s_n and c_n of every order (at least `order` entries each).
        method : str
            'auto' (exact spectrum when vacuum_decay or spectral_sigma is used, real-space
            products otherwise), 'spectral' or 'realspace'.
        vacuum_decay : bool
            Attenuate every harmonic by the Tersoff-Hamann factor
            D(q) = exp(-z_tip (sqrt(4 kappa^2 + q^2) - 2 kappa)) of its true wavevector q
            (see mylattice.spectral.vacuum_decay_factor). False reproduces the original
            mylattice density.
        z_tip : float
            Effective tip-sample distance in Angstrom.
        kappa : float, optional
            Wavefunction decay constant in 1/Angstrom (default from work_function).
        work_function : float
            Barrier height in eV (4.5 eV gives kappa = 1.087 1/Angstrom).
        spectral_sigma : float, optional
            Exact Gaussian blur exp(-sigma^2 q^2 / 2) with sigma in Angstrom.
        frac_shifts : array (L, 2), optional
            Translation of every lattice in its fractional coordinates.
        prune_tol : float, optional
            Drop components weaker than prune_tol times the strongest one. Default:
            exact (0) without damping, 1e-10 with vacuum decay or spectral blur.
        return_spectrum : bool
            Also return the Spectrum (None for the real-space method).
        cross_weights : str
            'uniform' (default): every cross product of order n has the factor cross_factors[n-1]
            (Eq. 7 of the paper). 'multinomial': cross products prod_l phi_l^m_l are also weighted by
            n! / prod_l m_l!, as in the expansion of a nonlinearity of the total field; with
            spectral.exponential_coefficients(beta, gamma, order) this is the exponential law
            rho = gamma F(sum_l phi_l) + (1 - gamma) sum_l F(phi_l), F(x) = (exp(beta x) - 1) / beta.
            Needs the spectral method.

        Returns
        -------
        density : 2D array
            Map normalized to [0, 1]; density[j, i] is the value at (x[i], y[j]).
        x, y : 1D arrays
        spectrum : Spectrum or None
            Only when return_spectrum is True.
        """
        x = np.linspace(-scan_area/2, scan_area/2, grid_size)
        y = np.linspace(-scan_area/2, scan_area/2, grid_size)
        self_factors, cross_factors = _resolve_factors(order, self_factors, cross_factors)
        method = _resolve_method(method, vacuum_decay, spectral_sigma, cross_weights)

        spectrum = None
        if method == "realspace":
            X, Y = np.meshgrid(x, y)
            density = _realspace_density(self.lattices, self.intensity, X, Y, high_order, order,
                                         unique_order, self_factors, cross_factors, frac_shifts)
        else:
            spectrum = self.compute_spectrum(order=order, high_order=high_order, unique_order=unique_order,
                                             self_factors=self_factors, cross_factors=cross_factors,
                                             vacuum_decay=vacuum_decay, z_tip=z_tip, kappa=kappa,
                                             work_function=work_function, spectral_sigma=spectral_sigma,
                                             frac_shifts=frac_shifts, cross_weights=cross_weights)
            if prune_tol is None:
                prune_tol = 1e-10 if (vacuum_decay or spectral_sigma) else 0.0
            density = _normalize_minmax(spectrum.evaluate(x, y, prune_tol=prune_tol))

        # Apply Gaussian filter (convolution)
        if gaussian_smearing is True:
            #sigma == Standard deviation for Gaussian kernel
            density = gaussian_filter(density, sigma=sigma)
            density = _normalize_minmax(density)

        if return_spectrum:
            return density, x, y, spectrum
        return density, x, y

    def compute_fft(self, density, x, use_window=False, window="circular", wind_alpha=0.3,
                    window_energy_normalize=True):
        """Windowed FFT magnitude of a density map: (magnitude, kx, ky), see windows_fft.density_fft."""
        return windows_fft.density_fft(density, x, use_window=use_window, window=window,
                                       wind_alpha=wind_alpha, window_energy_normalize=window_energy_normalize)

    def get_density(self, grid_size=500,scan_area=200,gaussian_smearing=False,sigma=0.5,high_order=True,order=2,unique_order=False,self_factors=None,cross_factors=None,plot_density=True,cmap="copper", get_FFT=False,use_window=False, window="circular", wind_alpha=0.3, window_energy_normalize=True,
                    method="auto", vacuum_decay=True, z_tip=2.0, kappa=None, work_function=4.5,
                    spectral_sigma=None, prune_tol=None, save_txt=True, fft_txt_kspace=False, show=True,
                    mark_orders=None, mark_threshold=1e-2, return_arrays=False, cross_weights="uniform"):
        """
        Get the electronic density formed by the multilattice structure.

        Computes the density (see compute_density for the physics parameters), writes
        STM_density.txt, plots it and, with get_FFT, computes, writes and plots its FFT.

        Parameters
        ----------
        grid_size, scan_area, gaussian_smearing, sigma, high_order, order, unique_order,
        self_factors, cross_factors, method, vacuum_decay, z_tip, kappa, work_function,
        spectral_sigma, prune_tol, cross_weights :
            See compute_density. By default the vacuum decay is on (z_tip = 2 Angstrom);
            vacuum_decay=False reproduces the original (paper) calculation exactly.
        plot_density : bool
            Plot the density map.
        cmap : str
            Colormap of the density plot.
        get_FFT : bool
            Compute, save and plot the FFT of the density.
        use_window, window, wind_alpha, window_energy_normalize :
            FFT window (see windows_fft.density_fft).
        save_txt : bool
            Write STM_density.txt (and STM_FFT.txt, reciprocal_neighbors.txt with get_FFT).
        fft_txt_kspace : bool
            Write the true kx, ky (1/Angstrom) in the first two columns of STM_FFT.txt.
            The default (False) keeps the original file, whose first two columns hold
            the real-space x, y grid.
        show : bool
            Call plt.show() after plotting.
        mark_orders : int or True, optional
            Also mark the harmonics of orders 2..mark_orders (True: up to `order`) on the
            FFT plot, from the exact spectrum, and write harmonic_peaks.txt.
        mark_threshold : float
            Only mark harmonics with an amplitude above mark_threshold times the strongest one.
        return_arrays : bool
            Return (density, X, Y, magnitude, kx, ky); the FFT entries are None without get_FFT.
        """
        density_smooth, x, y, spectrum = self.compute_density(
            grid_size=grid_size, scan_area=scan_area, gaussian_smearing=gaussian_smearing, sigma=sigma,
            high_order=high_order, order=order, unique_order=unique_order, self_factors=self_factors,
            cross_factors=cross_factors, method=method, vacuum_decay=vacuum_decay, z_tip=z_tip,
            kappa=kappa, work_function=work_function, spectral_sigma=spectral_sigma,
            prune_tol=prune_tol, return_spectrum=True, cross_weights=cross_weights)
        X, Y = np.meshgrid(x, y)

        title = "Electronic Density from MultiLattice Structure"
        if vacuum_decay:
            title += f" (vacuum decay, z = {z_tip:g} Ang)"

        # --- Save density x-y map ---
        if save_txt:
            density_flat = density_smooth.flatten()
            x_flat = X.flatten()
            y_flat = Y.flatten()
            data_to_save = np.column_stack((x_flat, y_flat, density_flat))
            np.savetxt(f"STM_density.txt", data_to_save, header="x\ty\tdensity", fmt="%.6e", delimiter="\t")


        if plot_density is True:
           plt.figure(figsize=(7, 7))
           plt.contourf(X, Y, density_smooth, levels=50, cmap=cmap)
           plt.colorbar(label="Density")
           plt.xlabel("x (Ang)")
           plt.ylabel("y (Ang)")
           plt.title(title)
           if show:
              plt.show()

        magnitude = kx = ky = None
        if get_FFT is True:

           magnitude, kx, ky = self.compute_fft(density_smooth, x, use_window=use_window, window=window,
                                                wind_alpha=wind_alpha,
                                                window_energy_normalize=window_energy_normalize)

           # --- Save FFT x-y map ---
           if save_txt:
              magnitude_flat = magnitude.flatten()
              if fft_txt_kspace:
                 KX, KY = np.meshgrid(kx, ky)
                 kx_flat = KX.flatten()
                 ky_flat = KY.flatten()
              else:
                 # original file layout: the first two columns hold the real-space x, y grid
                 kx_flat = X.flatten()
                 ky_flat = Y.flatten()
              data_to_save = np.column_stack((kx_flat, ky_flat, np.log1p(magnitude_flat)))
              np.savetxt(f"STM_FFT.txt", data_to_save, header="kx\tky\tfft", fmt="%.6e", delimiter="\t")


           plt.figure(figsize=(7, 7))
           plt.imshow(np.log1p(magnitude),  origin='lower', extent=[kx[0], kx[-1], ky[0], ky[-1]], cmap="inferno")
           plt.colorbar(label="Log Fourier Magnitude")

           plt.xlabel("kx (Ang-1)")
           plt.ylabel("ky (Ang-1)")
           plt.title("Fourier Transform of the Density with Enhanced Resolution")


           recip_list = []   # list to store all reciprocal-neighbor points
           colors = ['lime', 'w', 'c', 'b', 'g', 'violet', 'palegreen']


           for i, lattice in enumerate(self.lattices):
               color = colors[i % len(colors)]

               for k in lattice.reciprocal_neighbors:
                   # Save data point
                   recip_list.append([k[0], k[1], i + 1])  # i+1 identifies which lattice it came from

                   # Plot
                   plt.scatter(
                       k[0], k[1],
                       color=color, s=80,
                       facecolors='none',
                       marker='o',
                       label=f'Lattice {i+1}' if k is lattice.reciprocal_neighbors[0] else ""
                   )

           if mark_orders:
              if spectrum is None:
                 spectrum = self.compute_spectrum(order=order, high_order=high_order, unique_order=unique_order,
                                                  self_factors=self_factors, cross_factors=cross_factors,
                                                  vacuum_decay=False, cross_weights=cross_weights)
              self._mark_harmonics(spectrum, order if mark_orders is True else int(mark_orders),
                                   mark_threshold, kx, ky, save_txt)

           if save_txt:
              recip_array = np.array(recip_list, dtype=float)
              np.savetxt(
                 "reciprocal_neighbors.txt",
                 recip_array,
                 header="kx\tky\tlattice_index",
                 fmt="%.6e",
                 delimiter="\t"
              )


           if show:
              plt.show()

        if return_arrays:
            return density_smooth, X, Y, magnitude, kx, ky

    def _mark_harmonics(self, spectrum, max_order, threshold, kx, ky, save_txt):
        """Mark the harmonics of orders 2..max_order on the current FFT plot."""
        table = spectrum.peak_table(min_rel_amplitude=threshold)
        sel = (table["order"] >= 2) & (table["order"] <= max_order)
        k_lim = min(abs(kx[0]), abs(kx[-1]), abs(ky[0]), abs(ky[-1]))
        labelled = set()
        for q, order, mask in zip(table["q"][sel], table["order"][sel], table["lattice_mask"][sel]):
            cross = bin(int(mask)).count("1") > 1
            label = f"g{order} ({'cross' if cross else 'self'})"
            for sign in (1.0, -1.0):
                qx, qy = sign * q
                if abs(qx) > k_lim or abs(qy) > k_lim:
                    continue
                plt.scatter(qx, qy, s=60, facecolors='none', linewidths=1.0,
                            edgecolors='red' if cross else 'deepskyblue',
                            marker=HARMONIC_MARKERS.get(int(order), 'o'),
                            label=label if label not in labelled else "")
                labelled.add(label)
        if save_txt:
            data = np.column_stack((table["q"][sel], table["q_abs"][sel], table["order"][sel],
                                    table["lattice_mask"][sel], table["amplitude"][sel], table["damping"][sel]))
            np.savetxt("harmonic_peaks.txt", data, header="kx\tky\tq\torder\tlattice_mask\tamplitude\tdamping",
                       fmt="%.6e", delimiter="\t")
