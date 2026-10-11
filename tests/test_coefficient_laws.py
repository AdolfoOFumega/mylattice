"""Exponential coefficient law: rho = gamma F(sum_l phi_l) + (1 - gamma) sum_l F(phi_l), F(x) = (e^{beta x} - 1)/beta.

numpy engine (cross_weights='multinomial' + exponential_coefficients) against a direct real-space evaluation,
torch/numpy parity, the parameter space (beta, gamma as targets, s and c derived), the gauge, the refinement
variables and the defaults (paper model unchanged).
"""
import math

import numpy as np
import pytest

from mylattice import Lattice2D, MultiLattice, exponential_coefficients


def _direct(lattices, A, beta, gamma, N, x):
    X, Y = np.meshgrid(x, x)
    phis = []
    for l, lat in enumerate(lattices):
        p = np.zeros_like(X, dtype=complex)
        for G in lat.reciprocal_neighbors:
            for tau in lat.basis:
                p += np.exp(1j * (G[0] * (X - tau[0]) + G[1] * (Y - tau[1])))
        phis.append((A[l] / 2 * p).real)

    def F(u):
        return sum(beta ** (n - 1) / math.factorial(n) * u ** n for n in range(1, N + 1))
    return gamma * F(sum(phis)) + (1 - gamma) * sum(F(p) for p in phis)


@pytest.mark.parametrize("lattices,A", [
    ([Lattice2D("triangular", a=6.0), Lattice2D("triangular", a=5.0, alpha=15)], [1.0, 0.6]),
    ([Lattice2D("triangular", a=3.4), Lattice2D("honeycomb", a=2.46, alpha=7), Lattice2D("stripe", a=20, alpha=30)],
     [1.0, 0.6, 0.3])])
def test_exponential_law_is_a_mixture_of_nonlinearities(lattices, A):
    beta, gamma, N = 0.8, 1.7, 4
    sf, cf = exponential_coefficients(beta, gamma, N)
    x = np.linspace(-20, 20, 61)
    spec = MultiLattice(lattices, intensity=A).compute_spectrum(order=N, self_factors=sf, cross_factors=cf,
                                                               vacuum_decay=False, cross_weights="multinomial")
    direct = _direct(lattices, A, beta, gamma, N, x)
    assert np.abs(spec.evaluate(x, x) - direct).max() < 1e-10 * np.abs(direct).max()


def test_multinomial_weights_and_uniform_default():
    ml = MultiLattice([Lattice2D("triangular", a=6.0), Lattice2D("triangular", a=5.0, alpha=15)])
    st = ml.harmonic_structure(4)
    m = dict(zip(map(tuple, st.tuples.tolist()), st.multinomial()))
    assert m[(1, 1)] == 2 and m[(2, 1)] == 3 and m[(2, 2)] == 6 and m[(3, 1)] == 4 and m[(4, 0)] == 1
    w_default = st.tuple_weights([1.0, 0.5], [1, 0.1, 0.05, 0.01], [0, 0.2, 0.1, 0.02])
    w_uniform = st.tuple_weights([1.0, 0.5], [1, 0.1, 0.05, 0.01], [0, 0.2, 0.1, 0.02], cross_weights="uniform")
    assert np.array_equal(w_default, w_uniform)
    with pytest.raises(ValueError):
        st.tuple_weights([1.0, 0.5], [1, 0.1, 0.05, 0.01], [0, 0.2, 0.1, 0.02], cross_weights="other")
    with pytest.raises(ValueError):
        ml.compute_density(grid_size=8, order=2, vacuum_decay=False, method="realspace", cross_weights="multinomial")


torch = pytest.importorskip("torch")
yaml = pytest.importorskip("yaml")

from test_ml_core import NIBR2_CONFIG, T  # noqa: E402
from mylattice.ml.config import MLConfig  # noqa: E402
from mylattice.ml.generator import SyntheticGenerator  # noqa: E402
from mylattice.ml.params import ParameterSpace, exponential_factors  # noqa: E402
from mylattice.ml.refine import FitVariables  # noqa: E402
from mylattice.ml.torch_spectral import Grid, TorchSpectrum  # noqa: E402


def exponential_config(pixels=48):
    raw = yaml.safe_load(open(NIBR2_CONFIG))
    raw["image"].update(pixels=pixels, pixel_size=0.5)
    raw["system"]["coefficients"] = {"model": "exponential", "beta": {"log_uniform": [0.1, 5.0]},
                                     "gamma": {"log_uniform": [0.1, 10.0]}}
    return MLConfig(raw)


def test_torch_matches_numpy_with_multinomial_weights():
    lattices = [Lattice2D("honeycomb", a=2.456, alpha=11.0), Lattice2D("triangular", a=3.42, alpha=6.5),
                Lattice2D("stripe", a=27.7, alpha=63.5)]
    A, beta, gamma, N, z = [0.4, 1.0, 0.2], 1.3, 2.5, 3, 1.5
    ml = MultiLattice(lattices, intensity=A)
    sf, cf = exponential_coefficients(beta, gamma, N)
    frac = np.array([[0.1, 0.3], [0.7, 0.2], [0.4, 0.0]])
    spec = ml.compute_spectrum(order=N, self_factors=sf, cross_factors=cf, vacuum_decay=True, z_tip=z,
                               frac_shifts=frac, cross_weights="multinomial")
    grid = Grid(40, 0.5)
    x = grid.coords().numpy()
    ref = spec.evaluate(x, x)
    ts = TorchSpectrum(ml.harmonic_structure(N), [l.lattice_type for l in lattices], kappa=spec_kappa(),
                       cross_weights="multinomial").double()
    params = {"recip": T(ml.reciprocal_vectors())[None], "amps": T(A)[None], "s": T(sf)[None], "c": T(cf)[None],
              "frac": T(frac)[None], "z": T([z])}
    img = ts(params, grid, normalize=None, out_dtype=torch.float64)[0].numpy()
    assert np.abs(img - ref).max() < 1e-9 * np.abs(ref).max()
    assert ts.fingerprint.endswith("-multinomial")


def spec_kappa():
    from mylattice.spectral import decay_constant
    return decay_constant(4.5)


def test_parameter_space_targets_beta_gamma():
    config = exponential_config()
    assert config.system.cross_weights == "multinomial"
    ps = ParameterSpace(config.system)
    names = ps.scalar_names
    assert "beta" in names and "gamma" in names and not any(n[0] in "sc" and n[1:].isdigit() for n in names)
    p = ps.sample(64, torch.Generator().manual_seed(1))
    s, c = exponential_factors(p["beta"], p["gamma"], ps.N)
    assert torch.allclose(p["s"], s) and torch.allclose(p["c"], c)
    assert torch.allclose(p["s"][:, 1], p["beta"] / 2) and torch.allclose(p["c"][:, 2], p["gamma"] * p["beta"] ** 2 / 6)
    # encode -> decode (scalars) -> assemble keeps beta, gamma and the derived s, c
    enc = ps.encode(p)
    mean, std = ps.scalar_mean, ps.scalar_std
    scalars = {}
    for j, (name, prior, _, _) in enumerate(ps.scalars):
        t = enc["scalar"][:, j] * std[j] + mean[j]
        scalars[name] = (torch.exp(t) if prior.is_log else t, None, None, None)
    q = ps.assemble(scalars, {})
    assert torch.allclose(q["beta"], p["beta"]) and torch.allclose(q["c"], p["c"])
    # dict round trip
    d = ps.to_dict(p, 3)
    assert d["coefficient_model"] == "exponential" and d["cross_weights"] == "multinomial"
    r = ps.from_dict(d)
    assert abs(float(r["beta"][0]) - d["beta"]) < 1e-12 and torch.allclose(r["s"][0], p["s"][3])


def test_gauge_of_the_exponential_law():
    """(A_l, beta) -> (lambda A_l, beta / lambda) leaves the standardized image unchanged."""
    config = exponential_config()
    gen = SyntheticGenerator(config)
    p = gen.pspace.sample(2, torch.Generator().manual_seed(3))
    img = gen.render_clean(p, out_dtype=torch.float64)
    lam = 1.7
    q = dict(p)
    q["A"] = p["A"] * lam
    q["beta"] = p["beta"] / lam
    q["s"], q["c"] = exponential_factors(q["beta"], q["gamma"], gen.pspace.N)
    img2 = gen.render_clean(q, out_dtype=torch.float64)
    assert float((img - img2).abs().max()) < 1e-8


def test_fit_variables_reproduce_the_exponential_parameters():
    config = exponential_config()
    ps = ParameterSpace(config.system)
    p = ps.sample(1, torch.Generator().manual_seed(4))
    v = FitVariables(ps, p)
    q = v.physical()
    assert torch.allclose(q["s"], p["s"]) and torch.allclose(q["c"], p["c"])
    names = [n for n, _ in v.names()]
    assert "beta" in names and "gamma" in names and "s2" not in names


def test_default_is_the_paper_model():
    config = MLConfig(yaml.safe_load(open(NIBR2_CONFIG)))
    assert config.system.coefficient_model == "free" and config.system.cross_weights == "uniform"
    ps = ParameterSpace(config.system)
    assert "s2" in ps.scalar_names and "beta" not in ps.scalar_names
