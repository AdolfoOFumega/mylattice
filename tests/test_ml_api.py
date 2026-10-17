"""In-memory inference API (mylattice.ml.api): network result, refinement with progress and cancel, outputs."""
import json
import threading

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from test_ml_core import small_config  # noqa: E402
from mylattice.io import STMImage  # noqa: E402
from mylattice.ml.api import Cancelled, infer_network, load_network, refine  # noqa: E402
from mylattice.ml.generator import SyntheticGenerator  # noqa: E402
from mylattice.ml.train import run_dir, train  # noqa: E402


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("api")
    config = small_config(tmp, pixels=48)
    train(config, device="cpu", log=lambda m: None)
    gen = SyntheticGenerator(config, "cpu")
    truth = gen.pspace.from_dict({
        "lattices": {"HOPG": {"a": 2.40, "angle": 11.0, "amplitude": 0.6},
                     "NiBr2": {"a": 3.35, "angle": 6.0, "amplitude": 1.0},
                     "stripe": {"a": 21.0, "angle": 63.0, "amplitude": 0.4}},
        "s": [1.0, 0.8, 0.4], "c": [0.0, 5.0, 2.0], "z": 1.5,
        "frac": [[0.3, 0.6], [0.15, 0.8], [0.45, 0.0]], "drift": [0.0, 0.0]})
    with torch.no_grad():
        clean = gen.render_clean(truth, out_dtype=torch.float64)[0].numpy()
    image = STMImage(np.pad(clean, 8, mode="reflect"), gen.grid.dx, {"path": "synthetic"})
    return run_dir(config), image


def test_network_result(tiny):
    folder, image = tiny
    steps = []
    result = infer_network(image, folder, progress=lambda f, m: steps.append(f))
    assert result.stage == "network" and steps[-1] == 1.0 and steps == sorted(steps)
    assert result.arrays["experiment"].shape == result.arrays["model"].shape == (48, 48)
    assert result.arrays["log_power_experiment"].shape[1] == len(result.arrays["kx"])
    keys = {r["key"] for r in result.estimates}
    assert {"a.HOPG", "a.NiBr2", "angle.NiBr2", "twist.HOPG", "A.HOPG", "z"} <= keys
    a = next(r for r in result.estimates if r["key"] == "a.NiBr2")
    assert a["low"] <= a["value"] <= a["high"] and a["source"] == "network"
    assert -1 <= result.metrics["real_space_corr"] <= 1
    assert result.system().layers[0].name == "HOPG"
    assert load_network(folder) is load_network(folder)          # cached


def test_refine_progress_cancel_and_files(tiny, tmp_path):
    folder, image = tiny
    result = infer_network(image, folder, polish_registry=False)
    a_network = result.params["lattices"]["NiBr2"]["a"]
    fractions = []
    refined = refine(result, iterations=12, twins=False, progress=lambda f, m: fractions.append(f))
    assert refined.stage == "refined" and fractions[-1] == 1.0
    assert all(b >= a - 1e-9 for a, b in zip(fractions, fractions[1:]))
    assert any(r["source"].startswith("refined") for r in refined.estimates)
    assert result.params["lattices"]["NiBr2"]["a"] == a_network          # the network result is unchanged
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(Cancelled):
        refine(result, iterations=12, twins=False, cancel=cancel)
    out = refined.save(str(tmp_path / "out"))
    for name in ("fit.json", "report.json", "comparison.png", "arrays.npz", "reconstruct_main.py"):
        assert (tmp_path / "out" / name).exists()
    report = json.loads((tmp_path / "out" / "report.json").read_text())
    assert {"fit", "derived", "metrics", "network", "laplace_std"} <= set(report)
