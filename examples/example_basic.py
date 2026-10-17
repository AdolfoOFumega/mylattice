# examples/example_basic.py: the original low-level interface (Lattice2D, MultiLattice.get_density).
# For the interface of the paper (Layer, Heterostructure) see examples/paper/ and tutorials/.

from mylattice import Lattice2D, MultiLattice

phase_0 = 0
theta = 30.0  # moire angle
a_t = 3.35    # lattice parameter

lattice1 = Lattice2D(lattice_type="triangular", a=a_t, alpha=phase_0)
lattice2 = Lattice2D(lattice_type="triangular", a=a_t, alpha=phase_0 + theta)

multi_lattice = MultiLattice([lattice1, lattice2], intensity=[0.5, 0.5])

multi_lattice.get_density(
    grid_size=150,
    scan_area=100,
    cmap="Blues_r",
    high_order=True,
    sigma=0.1,
    get_FFT=True,
    use_window=True,
    window="hexagonal",
)

