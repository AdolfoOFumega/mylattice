"""Two-step protocol: the step-2 config pins the geometry of a step-1 fit and keeps the amplitudes free."""
import math

import pytest
import yaml

torch = pytest.importorskip("torch")

from test_ml_core import NIBR2_CONFIG  # noqa: E402
from mylattice.ml.cli import condition_config  # noqa: E402
from mylattice.ml.config import MLConfig  # noqa: E402
from mylattice.ml.params import ParameterSpace  # noqa: E402


def test_condition_config_pins_the_geometry():
    raw = yaml.safe_load(open(NIBR2_CONFIG))
    fit = {"lattices": {"HOPG": {"type": "honeycomb", "a": 2.42, "angle": 11.0, "amplitude": 0.4},
                        "NiBr2": {"type": "triangular", "a": 3.36, "angle": 64.0, "amplitude": 1.0},
                        "stripe": {"type": "stripe", "a": 26.6, "angle": 63.5, "amplitude": 0.3}},
           "s": [1.0, 0.8, 0.4], "c": [0.0, 5.0, 2.0], "z": 1.0}
    new = condition_config(raw, fit, rel_a=0.005, angle=0.3, steps=1000)
    config = MLConfig(new)
    assert new["name"].endswith("_cond") and new["train"]["steps"] == 1000
    ps = ParameterSpace(config.system)
    sample = ps.sample(256, torch.Generator().manual_seed(0))
    names = [lat.name for lat in config.system.lattices]
    for l, name in enumerate(names):
        a = sample["a"][:, l]
        assert float((a / fit["lattices"][name]["a"] - 1).abs().max()) <= 0.0051
    # NiBr2 (reference, 60 deg period) at 64 deg is pinned at 4 deg, inside the original [0, 60) window
    ref = names.index("NiBr2")
    alpha = sample["alpha"][:, ref]
    assert float(((alpha - 4.0 + 30) % 60 - 30).abs().max()) <= 0.3 + 1e-9
    # twist HOPG - NiBr2 = 11 - 64 = -53 = +7 (mod 60)
    hopg = names.index("HOPG")
    twist = (sample["alpha"][:, hopg] - sample["alpha"][:, ref] + 30) % 60 - 30
    assert float((twist - 7.0).abs().max()) <= 0.6 + 1e-9
    # amplitudes keep their wide priors
    assert new["system"]["lattices"][hopg]["amplitude"] == raw["system"]["lattices"][hopg]["amplitude"]
    assert new["system"]["coefficients"] == raw["system"]["coefficients"]
    assert new["reference_fit"]["lattices"]["HOPG"]["a"] == 2.42
    assert not math.isnan(float(sample["A"].sum()))


def test_network_widths_from_the_step1_posterior():
    from mylattice.ml.cli import network_widths
    raw = yaml.safe_load(open(NIBR2_CONFIG))
    report = {"network": {
        "scalar": {"a.HOPG": {"value": 2.44, "low68": 2.432, "high68": 2.453},
                   "a.NiBr2": {"value": 3.377, "low68": 3.3765, "high68": 3.3775},
                   "a.stripe": {"value": 26.7, "low68": 26.45, "high68": 27.0}},
        "angle": {"theta.NiBr2": {"value": 6.57, "std": 0.08}, "dtheta.HOPG": {"value": 4.9, "std": 0.3},
                  "dtheta.stripe": {"value": 57.9, "std": 0.34}}}}
    w = network_widths(report, raw)
    assert abs(w["HOPG"]["a"] - 3 * 0.0105 / 2.44) < 1e-9          # 3 sigma
    assert w["NiBr2"]["a"] == 0.002                                  # clipped at the lower bound
    assert abs(w["NiBr2"]["angle"] - 0.24) < 1e-9 and abs(w["HOPG"]["angle"] - 0.9) < 1e-9
    fit = {"lattices": {"HOPG": {"type": "honeycomb", "a": 2.44, "angle": 11.5, "amplitude": 0.7},
                        "NiBr2": {"type": "triangular", "a": 3.377, "angle": 6.57, "amplitude": 1.0},
                        "stripe": {"type": "stripe", "a": 26.7, "angle": 64.5, "amplitude": 0.04}},
           "s": [1.0, 1.6, 0.1], "c": [0.0, 2.5, 5.0], "z": 4.0}
    new = condition_config(raw, fit, widths=w)
    lo, hi = new["system"]["lattices"][0]["a"]["log_uniform"]
    assert abs(hi / 2.44 - 1 - w["HOPG"]["a"]) < 1e-9
    MLConfig(new)
