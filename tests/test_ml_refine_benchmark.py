"""Benchmark of network + refinement on synthetic images and calibration of the refinement uncertainties."""
import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("yaml")

from test_ml_core import small_config  # noqa: E402
from mylattice.ml.generator import SyntheticGenerator  # noqa: E402
from mylattice.ml.infer import calibrated_intervals  # noqa: E402
from mylattice.ml.refine_benchmark import benchmark_refinement, calibrate_refinement, recipe_subset  # noqa: E402


def test_recipe_subset_matches_the_full_recipe(tmp_path):
    gen = SyntheticGenerator(small_config(tmp_path, pixels=32), "cpu")
    recipe = gen.make_recipe(300, 7)
    full, info = gen.recipe_images(recipe, dtype=torch.float64)
    images, params, sub_info = recipe_subset(gen, recipe, 250, 20)       # crosses the chunk boundary at 256
    assert images.shape[0] == 20
    np.testing.assert_allclose(images.numpy(), full[250:270].numpy())
    np.testing.assert_allclose(params["a"].numpy(), recipe["params"]["a"][250:270].numpy())


def test_benchmark_and_calibration(tmp_path):
    from mylattice.ml.train import train
    config = small_config(tmp_path, pixels=48)
    out = train(config, device="cpu", log=lambda m: None)
    checkpoint = os.path.join(out, "best.pt")
    bundle = str(tmp_path / "bench.npz")
    result = benchmark_refinement(checkpoint, n_recipe=16, start=0, count=2, iterations=20, twins=False,
                                  out=bundle, log=lambda m: None)
    assert result["err_fit"].shape == (2, len(result["scalar_names"]))
    assert np.isfinite(result["corr_fit"]).all() and (result["seconds"] > 0).all()
    report = calibrate_refinement([bundle] * 6, out=str(tmp_path / "cal.json"), log=lambda m: None)
    assert report["n"] == 12
    assert set(report["median_error"]) == set(map(str, result["scalar_names"])) | set(map(str, result["angle_names"]))
    assert all(v > 0 for v in report["scale"].values())
    assert json.load(open(tmp_path / "cal.json"))["n"] == 12


def test_calibrated_intervals_scale_the_laplace_std(tmp_path):
    gen = SyntheticGenerator(small_config(tmp_path, pixels=32), "cpu")
    ps = gen.pspace
    params = ps.sample(1, torch.Generator().manual_seed(1))
    names = [lat.name for lat in ps.system.lattices]
    laplace = {f"alpha.{n}": {"std": 0.01, "unit": "deg"} for n in names}
    laplace.update({name: {"std": 0.02, "unit": "relative"} for name in ps.scalar_names if name != "z"})
    laplace["z"] = {"std": 0.1, "unit": "A"}
    scale = {name: 3.0 for name in ps.scalar_names + ps.angle_names}
    out = calibrated_intervals(ps, params, laplace, {"scale": scale})
    a = out["scalar"]["a.NiBr2"]
    assert a["low68"] < a["value"] < a["high68"]
    np.testing.assert_allclose(np.log(a["high68"] / a["value"]), 0.06)
    np.testing.assert_allclose(out["scalar"]["z"]["high68"] - out["scalar"]["z"]["value"], 0.3)
    twist = [n for n in ps.angle_names if n.startswith("dtheta.")][0]
    np.testing.assert_allclose(out["angle"][twist]["std"], 3.0 * np.hypot(0.01, 0.01))


def test_no_prior_from_an_estimate_at_the_edge_of_the_training_range(tmp_path):
    from mylattice.ml.refine import FitVariables
    gen = SyntheticGenerator(small_config(tmp_path, pixels=32), "cpu")
    ps = gen.pspace
    params = ps.sample(1, torch.Generator().manual_seed(2))
    t = lambda v: torch.tensor([v], dtype=torch.float64)  # noqa: E731
    scalars = {}
    for name, prior, _, _ in ps.scalars:
        lo, hi = prior.bounds()
        mid = (lo * hi) ** 0.5 if prior.is_log else 0.5 * (lo + hi)
        scalars[name] = (t(mid), t(0.1), t(mid * 0.9 if prior.is_log else mid - 0.1), t(mid * 1.1 if prior.is_log else mid + 0.1))
    name = [n for n in ps.scalar_names if n.startswith("A.")][0]
    lo, hi = dict((n, p.bounds()) for n, p, _, _ in ps.scalars)[name]
    scalars[name] = (t(lo * 1.05), t(0.1), t(lo * 0.95), t(lo * 1.15))       # interval beyond the lower bound
    v = FitVariables(ps, params)
    v.set_prior(scalars)
    assert v.prior_skipped == [name]
