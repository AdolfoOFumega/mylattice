import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from numba import njit
from itertools import product
from . import windows_fft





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
        area = np.cross(a1, a2)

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
            num_shells=num_shells,
            max_index=max_index,
            shell_tolerance=shell_tolerance
        )
        return shells[0] if shells else []



def exponent_tuples(n, n_lattices):
    """
    Generate all exponent tuples (a1, a2, ..., aN)
    such that a1 + a2 + ... + aN = n.
    """
    for exps in product(range(n + 1), repeat=n_lattices):
        if sum(exps) == n:
            yield exps
        
class MultiLattice:
    def __init__(self, lattices, intensity=None):
        """Combine multiple lattices with given intensity factors."""
        self.lattices = lattices
        self.intensity = intensity if intensity else [1.0] * len(lattices)
        self.harmonic_components = self.collect_harmonic_components()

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
        
        
    def get_density(self, grid_size=500,scan_area=200,gaussian_smearing=False,sigma=0.5,high_order=True,order=2,unique_order=False,self_factors=None,cross_factors=None,plot_density=True,cmap="copper", get_FFT=False,use_window=False, window="circular", wind_alpha=0.3, window_energy_normalize=True):
        """Get the electronic density formed by the multilattice structure."""
        x = np.linspace(-scan_area/2, scan_area/2, grid_size)
        y = np.linspace(-scan_area/2, scan_area/2, grid_size)
        X, Y = np.meshgrid(x, y)
        
        # Default factors
        if self_factors is None:
            self_factors = [1.0] + [0.0] * (order - 1)

        if cross_factors is None:
            cross_factors = [0.0] + [1.0] * (order - 1)

        # Safety check
        if len(self_factors) < order:
            raise ValueError("self_factors must have at least `order` entries.")

        if len(cross_factors) < order:
            raise ValueError("cross_factors must have at least `order` entries.")
        

        density = np.zeros_like(X, dtype=np.complex128)
        
        
        PWs = np.zeros_like(X, dtype=np.complex128)
       
        # Store one plane-wave field per lattice
        PW_lattices = []

        for i, lattice in enumerate(self.lattices):
            intensity_factor = self.intensity[i]
            PW_i = np.zeros_like(X, dtype=np.complex128)

            for k in lattice.reciprocal_neighbors:
                for basis_atom in lattice.basis:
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
        density = density - np.min(density)
        density = density / np.max(density)
        
        
        
        # Apply Gaussian filter (convolution)
        if gaussian_smearing is True:
           #sigma == Standard deviation for Gaussian kernel
           density_smooth = gaussian_filter(density, sigma=sigma)
           density_smooth = density_smooth-np.min(density_smooth)
           density_smooth = density_smooth/np.max(density_smooth)
             
        else:
           density_smooth = density
           
           
        # --- Save density x-y map ---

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
           plt.title("Electronic Density from MultiLattice Structure")
           plt.show()
    

        if get_FFT is True:
       
           dx = x[1] - x[0]  # real-space resolution
           kx = np.fft.fftshift(np.fft.fftfreq(grid_size, d=dx)) * 2 * np.pi
           ky = np.fft.fftshift(np.fft.fftfreq(grid_size, d=dx)) * 2 * np.pi
    

           # >>> Windowing <<<
           if use_window:
              if window=="hexagonal":
                 w = windows_fft.hex_window(density_smooth.shape, alpha=wind_alpha, orientation="flat")
                 if window_energy_normalize:
                    # keep overall L2 “energy” comparable after windowing
                    nz = np.sqrt(np.sum(w**2))
                    if nz > 0: w = w / nz * np.sqrt(w.size)
                 tapered = density_smooth * w
              elif window=="circular":
                 w = windows_fft.circular_window(density_smooth.shape, alpha=wind_alpha)
                 if window_energy_normalize:
                    # keep overall L2 “energy” comparable after windowing
                    nz = np.sqrt(np.sum(w**2))
                    if nz > 0: w = w / nz * np.sqrt(w.size)
                 tapered = density_smooth * w
           else:
              tapered = density_smooth
        
        
           # FFT
           ft_density = np.fft.fftshift(np.fft.fft2(tapered))
           magnitude = np.abs(ft_density)
        
        
           # --- Save FFT x-y map ---

           magnitude_flat = magnitude.flatten()
           kx_flat = X.flatten()
           ky_flat = Y.flatten()
           data_to_save = np.column_stack((kx_flat, ky_flat, np.log1p(magnitude_flat)))
           np.savetxt(f"STM_FFT.txt", data_to_save, header="kx\tky\tfft", fmt="%.6e", delimiter="\t")
           
        
           plt.figure(figsize=(7, 7))
           plt.imshow(np.log1p(magnitude),  origin='lower', extent=[kx[0], kx[-1], ky[0], ky[-1]], cmap="inferno")
           #sq=1
           #plt.imshow(np.log1p(magnitude), extent=[-sq, sq, -sq, sq], cmap="gray", vmin=10, vmax=20)
           #plt.imshow(np.log1p(magnitude), cmap="gray", vmin=10, vmax=20)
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

           recip_array = np.array(recip_list, dtype=float)
           np.savetxt(
              "reciprocal_neighbors.txt",
              recip_array,
              header="kx\tky\tlattice_index",
              fmt="%.6e",
              delimiter="\t"
           )


           plt.show()



