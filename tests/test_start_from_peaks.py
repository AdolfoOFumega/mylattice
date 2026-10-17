"""analysis.start_from_peaks: a starting system read off the Fourier peaks (visible and hidden lattices)."""
import numpy as np
import pytest

from mylattice.analysis import start_from_peaks
from mylattice.examples import load_system, synthetic_image
from mylattice.heterostructure import ANGLE_PERIOD


def _angle_error(found, truth, layer):
    period = ANGLE_PERIOD.get(truth.layer(layer).lattice_type, 360.0)
    return (found.layer(layer).angle - truth.layer(layer).angle + period / 2) % period - period / 2


def _perturbed(system, seed):
    rng = np.random.default_rng(seed)
    start = system.copy()
    for layer in start.layers:
        if layer.tie is None:
            layer.a *= 1 + rng.uniform(-0.03, 0.03)
            layer.angle += rng.uniform(-8, 8)
    return start


@pytest.mark.parametrize("name", ["fig1_bilayer", "graphene_hbn", "mos2_wse2"])
def test_visible_lattices_from_their_first_order_peaks(name):
    truth, st = load_system(name)
    image = synthetic_image(truth, size=st["size"], pixels=st["pixels"], noise=0.1, line_noise=0.05, seed=1)
    found, report = start_from_peaks(image, _perturbed(truth, 0))
    assert [r["method"] for r in report] == ["peaks"] * len(report)
    for layer in truth.layers:
        assert abs(found.layer(layer.name).a / layer.a - 1) < 0.01            # 3 % off before
        assert abs(_angle_error(found, truth, layer.name)) < 0.1             # 8 deg off before


def test_twisted_homobilayer_one_ring_detected_and_the_other_from_the_moire():
    truth, st = load_system("twisted_bilayer_graphene")                       # the two rings 0.06 1/A apart
    image = synthetic_image(truth, size=st["size"], pixels=st["pixels"], noise=0.1, line_noise=0.05, seed=1)
    for seed in (0, 1):
        found, report = start_from_peaks(image, _perturbed(truth, seed))
        methods = {r["layer"]: r["method"] for r in report}
        assert methods["top"] == "peaks"                                     # the stronger layer takes the ring
        twist = (found.layer("top").angle - found.layer("bottom").angle + 30.0) % 60.0 - 30.0
        assert abs(twist - 1.1) < 0.15


def test_no_peaks_keeps_the_system():
    truth, st = load_system("fig1_bilayer")
    flat = synthetic_image(truth, size=st["size"], pixels=st["pixels"])
    flat.data = np.random.default_rng(0).normal(size=flat.data.shape)
    found, report = start_from_peaks(flat, truth, search_hidden=False)
    assert all(r["method"] == "kept" for r in report)
    assert [l.angle for l in found.layers] == [l.angle for l in truth.layers]
