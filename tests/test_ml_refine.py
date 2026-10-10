"""Registry estimation and differentiable refinement on synthetic images with known parameters."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("yaml")

from test_ml_core import small_config  # noqa: E402
from mylattice.ml.generator import SyntheticGenerator  # noqa: E402
from mylattice.ml.reconstruct import image_metrics  # noqa: E402
from mylattice.ml.refine import FitVariables, Refiner  # noqa: E402


@pytest.fixture
def synthetic(tmp_path):
    config = small_config(tmp_path, pixels=96)
    gen = SyntheticGenerator(config, "cpu")
    truth = gen.pspace.from_dict({
        "lattices": {"HOPG": {"a": 2.40, "angle": 11.0, "amplitude": 0.6},
                     "NiBr2": {"a": 3.35, "angle": 6.0, "amplitude": 1.0},
                     "stripe": {"a": 21.0, "angle": 63.0, "amplitude": 0.4}},
        "s": [1.0, 0.8, 0.4], "c": [0.0, 5.0, 2.0], "z": 1.5,
        "frac": [[0.3, 0.6], [0.15, 0.8], [0.45, 0.0]], "drift": [0.01, -0.005]})
    with torch.no_grad():
        clean = gen.render_clean(truth, out_dtype=torch.float64)[0]
    noisy = clean + 0.05 * torch.randn(clean.shape, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    return gen, truth, noisy.numpy()


def perturbed(truth):
    start = {k: v.clone() for k, v in truth.items()}
    start["a"] = start["a"] * torch.tensor([[1.02, 0.985, 1.03]], dtype=torch.float64)
    start["alpha"] = start["alpha"] + torch.tensor([[0.8, -0.7, 1.0]], dtype=torch.float64)
    start["A"] = start["A"] * torch.tensor([[1.5, 1.0, 0.7]], dtype=torch.float64)
    start["frac"] = torch.zeros_like(start["frac"])
    start["drift"] = torch.zeros_like(start["drift"])
    return start


def test_registry_recovers_the_real_space_pattern(synthetic):
    gen, truth, image = synthetic
    refiner = Refiner(gen, image)
    variables = FitVariables(gen.pspace, {**truth, "frac": torch.zeros_like(truth["frac"])})
    refiner.register(variables)
    assert image_metrics(refiner, variables)["real_space_corr"] > 0.95


def test_refinement_from_a_perturbed_start(synthetic):
    gen, truth, image = synthetic
    refiner = Refiner(gen, image)
    variables = FitVariables(gen.pspace, perturbed(truth))
    refiner.register(variables)
    before = image_metrics(refiner, variables)["real_space_corr"]
    refiner.fit(variables, iterations=200, log=lambda m: None)
    after = image_metrics(refiner, variables)
    fitted = variables.physical()
    assert after["real_space_corr"] > max(0.97, before)
    np.testing.assert_allclose(fitted["a"].detach()[0, :2], truth["a"][0, :2], rtol=5e-3)
    twist = float(fitted["alpha"][0, 0].detach() - fitted["alpha"][0, 1].detach())
    assert abs(twist - 5.0) < 0.2
    sigma = refiner.laplace(variables)
    assert "a.NiBr2" in sigma and sigma["a.NiBr2"]["std"] > 0


def test_moire_twins_keep_the_moire_wavevector(synthetic):
    from mylattice.ml.params import _first_shell
    gen, truth, _ = synthetic
    ps = gen.pspace
    shell = lambda p, l: _first_shell(ps.system.lattices[l].lattice_type, p["a"][:1, l], p["b"][:1, l],  # noqa: E731
                                      p["alpha"][:1, l], ps.first_indices[l])[0]
    G_h, G_n = shell(truth, 0), shell(truth, 1)
    diff = (G_h[:, None] - G_n[None]).reshape(-1, 2)
    q = diff[diff.norm(dim=-1).argmin()]
    twins = ps.moire_twins(truth)
    assert len(twins) >= 3
    for label, twin in twins:
        d = (shell(twin, 0)[:, None] - G_n[None]).reshape(-1, 2)
        assert float((d - q).norm(dim=-1).min()) < 1e-9, label
        assert not torch.allclose(twin["a"][0, 0], truth["a"][0, 0])


def test_network_prior_penalty(synthetic):
    gen, truth, _ = synthetic
    variables = FitVariables(gen.pspace, truth)
    sd = torch.tensor([0.3], dtype=torch.float64)
    scalars = {"A.HOPG": (None, sd, None, None), "s2": (None, sd, None, None), "z": (None, sd, None, None)}
    variables.set_prior(scalars, weight=1.0)
    assert float(variables.prior_penalty()) == 0.0
    with torch.no_grad():
        variables.u["logs"][0] += 0.3 / 0.08                    # one prior std in log s2
    assert abs(float(variables.prior_penalty()) - 0.5) < 1e-9
