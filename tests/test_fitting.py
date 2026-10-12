"""CPU refinement of a system file against a measured image (needs torch)."""
import os

import numpy as np
import pytest

pytest.importorskip("torch")
from mylattice import Heterostructure, Layer  # noqa: E402
from mylattice.fitting import fit_image, ml_config  # noqa: E402


def truth():
    return Heterostructure([Layer("I", "triangular", a=6.0, angle=0.0, amplitude=1.0),
                            Layer("II", "triangular", a=5.0, angle=15.0, amplitude=0.62)],
                           order=3, beta=0.32, gamma=1.0, z=0.5)


def test_ml_config_gauge_and_priors(tmp_path):
    img = truth().simulate(size=60.0, pixels=96).image
    np.save(tmp_path / "m.npy", img[::-1])
    start = truth().copy()
    start.layers[0].amplitude = 2.0                          # reference = strongest layer -> A = 1, beta * 2
    raw = ml_config(start, str(tmp_path / "m.npy"), size=60.0, pixels=96)
    lat = {l["name"]: l for l in raw["system"]["lattices"]}
    assert lat["I"]["amplitude"] == {"fixed": 1.0}
    assert raw["reference_fit"]["beta"] == pytest.approx(0.64)
    assert lat["II"]["angle"]["relative_to"] == "I"
    assert raw["image"]["pixels"] == 96 and raw["experiment"]["scan_size"] == pytest.approx(60.0)


def test_fit_recovers_geometry(tmp_path):
    rng = np.random.default_rng(2)
    img = truth().simulate(size=60.0, pixels=96).image
    img = img + 0.1 * img.std() * rng.normal(size=img.shape)
    path = str(tmp_path / "m.npy")
    np.save(path, img[::-1])
    start = truth().copy()
    start.layers[0].a, start.layers[1].a = 6.06, 4.95
    start.layers[1].angle = 15.6
    fitted = fit_image(start, path, out=str(tmp_path / "fit"), size=60.0, pixels=96, iterations=200, verbose=False)
    assert fitted.layers[0].a == pytest.approx(6.0, rel=2e-3)
    assert fitted.layers[1].a == pytest.approx(5.0, rel=2e-3)
    assert (fitted.layers[1].angle - fitted.layers[0].angle) == pytest.approx(15.0, abs=0.1)
    for name in ("fitted_system.yaml", "comparison.png", "assignment.csv", "fit.json", "refine_config.yaml"):
        assert os.path.exists(os.path.join(tmp_path, "fit", name))
