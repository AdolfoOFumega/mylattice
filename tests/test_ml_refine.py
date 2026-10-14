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
    twins = ps.moire_twins(truth, max_twins=50)
    assert len(twins) >= 3
    for label, twin in twins:
        # the visible harmonic (here the first-order moire q) is kept at the same order: partners rotated by 60 m
        d = (shell(twin, 0)[:, None] - G_n[None]).reshape(-1, 2)
        assert float((d - q).norm(dim=-1).min()) < 1e-9, label
        assert not torch.allclose(twin["a"][0, 0], truth["a"][0, 0])


def test_moire_twins_through_a_cdw(tmp_path):
    """TaSe2/HOPG-like stack: HOPG seen only through G_HOPG - G_TaSe2 - q_CDW (the sqrt3 ring of the CDW).
    From a wrong twin (a_HOPG = 0.80 a_TaSe2), the twins include the graphite solution (0.703 a_TaSe2),
    which is the most plausible one under a graphite prior."""
    import yaml
    from mylattice.ml.config import load_config
    from mylattice.ml.params import ParameterSpace
    path = tmp_path / "tase2.yaml"
    path.write_text(yaml.safe_dump({
        "name": "tase2_twins",
        "system": {
            "order": 3, "reference": "TaSe2",
            "lattices": [
                {"name": "HOPG", "type": "honeycomb", "a": {"log_uniform": [2.2, 2.75]},
                 "angle": {"relative_to": "TaSe2", "uniform": [-30.0, 30.0]},
                 "amplitude": {"log_uniform": [0.02, 5.0]}},
                {"name": "TaSe2", "type": "triangular", "a": {"log_uniform": [3.1, 3.9]},
                 "angle": {"uniform": [0.0, 60.0]}, "amplitude": {"fixed": 1.0}},
                {"name": "CDW", "tie": {"to": "TaSe2", "superstructure": "sqrt13"},
                 "amplitude": {"log_uniform": [0.5, 100.0]}}],
            "coefficients": {"s": {2: {"log_uniform": [0.005, 3.0]}, 3: {"log_uniform": [0.0005, 1.0]}},
                             "c": {2: {"log_uniform": [0.02, 10.0]}, 3: {"log_uniform": [0.005, 5.0]}}},
            "transfer": {"kappa": 1.087, "z": {"uniform": [0.0, 5.0]}, "blur_sigma": {"fixed": 0.0}}},
        "image": {"pixels": 64, "pixel_size": 0.4}}))
    ps = ParameterSpace(load_config(str(path)).system)
    a_t = 3.47

    def params(a_h, angle_h):
        return ps.from_dict({"lattices": {"HOPG": {"a": a_h, "angle": angle_h, "amplitude": 0.4},
                                          "TaSe2": {"a": a_t, "angle": 0.0}, "CDW": {"amplitude": 8.0}},
                             "s": [1.0, 0.05, 0.005], "c": [0.0, 0.07, 0.01], "z": 0.0})

    # the graphite-like solution: G_HOPG - G_TaSe2 - q_CDW is a sqrt3 x sqrt3 R30 vector of the CDW lattice
    twins = ps.moire_twins(params(0.703 * a_t, 0.89), max_twins=100)
    wrong = [t for _, t in twins if abs(float(t["a"][0, 0]) / a_t - 0.800) < 0.003]
    assert wrong, [round(float(t["a"][0, 0]) / a_t, 3) for _, t in twins]
    back = ps.moire_twins(wrong[0], max_twins=100)
    assert any(abs(float(t["a"][0, 0]) / a_t - 0.703) < 0.002 for _, t in back)
    best = ps.moire_twins(wrong[0])[0][1]                # inside the prior and closest to its centre (2.46 A)
    assert ps.prior_violation(best) == 0.0
    assert abs(float(best["a"][0, 0]) / a_t - 0.703) < 0.002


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


def test_gradients_finite_with_two_commensurate_superstructures(tmp_path):
    """sqrt13 CDW and its sqrt3 x sqrt3 R30 reconstruction tied to the same parent: cross terms at exactly q = 0
    (e.g. q_CDW - 2 q_sqrt3) must not give NaN gradients."""
    import math
    from mylattice.ml.config import MLConfig
    raw = {"name": "tase2_sqrt3", "system": {
        "order": 3, "reference": "TaSe2",
        "lattices": [{"name": "TaSe2", "type": "triangular", "a": {"log_uniform": [3.3, 3.6]},
                      "angle": {"uniform": [0.0, 60.0]}, "amplitude": {"fixed": 1.0}},
                     {"name": "CDW", "tie": {"to": "TaSe2", "superstructure": "sqrt13"},
                      "amplitude": {"log_uniform": [0.5, 50.0]}},
                     {"name": "CDW3", "tie": {"to": "TaSe2", "scale": math.sqrt(39.0), "angle": 13.897886248014 + 30.0},
                      "amplitude": {"log_uniform": [0.05, 50.0]}}],
        "coefficients": {"s": {2: {"log_uniform": [0.01, 3.0]}, 3: {"log_uniform": [0.01, 3.0]}},
                         "c": {2: {"log_uniform": [0.02, 10.0]}, 3: {"log_uniform": [0.02, 10.0]}}},
        "transfer": {"kappa": 1.087, "z": {"uniform": [0.0, 4.0]}, "blur_sigma": {"fixed": 0.0}}},
        "image": {"pixels": 48, "pixel_size": 0.5}, "storage": {"root": str(tmp_path)}}
    gen = SyntheticGenerator(MLConfig(raw), "cpu")
    truth = gen.pspace.from_dict({"lattices": {"TaSe2": {"a": 3.48, "angle": 5.0}, "CDW": {"amplitude": 5.0},
                                               "CDW3": {"amplitude": 2.0}},
                                  "s": [1.0, 0.1, 0.05], "c": [0.0, 0.3, 0.1], "z": 1.0})
    with torch.no_grad():
        image = gen.render_clean(truth, out_dtype=torch.float64)[0].numpy()
    refiner = Refiner(gen, image)
    variables = FitVariables(gen.pspace, truth)
    loss = refiner.loss(variables, "both", 0.5)
    loss.backward()
    for key, u in variables.u.items():
        if u.grad is not None:
            assert torch.isfinite(u.grad).all(), key


def test_refinement_survives_a_non_finite_loss(synthetic):
    """A failing simulation in the middle of a stage restores the last finite parameters and goes on."""
    gen, truth, image = synthetic
    refiner = Refiner(gen, image)
    variables = FitVariables(gen.pspace, perturbed(truth))
    refiner.register(variables)
    calls = {"n": 0}
    original = refiner.loss

    def flaky(v, kind, smooth):
        calls["n"] += 1
        if calls["n"] in (5, 40):
            raise RuntimeError("simulated failure")
        if calls["n"] == 20:
            return original(v, kind, smooth) * float("nan")
        return original(v, kind, smooth)

    refiner.loss = flaky
    refiner.fit(variables, iterations=60, lbfgs_steps=1, log=lambda m: None)
    refiner.loss = original
    assert all(bool(torch.isfinite(t).all()) for t in variables.physical().values())
    assert image_metrics(refiner, variables)["real_space_corr"] > 0.5
