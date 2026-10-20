"""High-level interface: Layer, Heterostructure, Simulation, HarmonicTable."""
import json

import numpy as np
import pytest

from mylattice import Heterostructure, Layer, MultiLattice, Lattice2D, exponential_coefficients


def fig1(order=3, z=0.0):
    return Heterostructure([Layer("I", "triangular", a=6.0, angle=0.0, amplitude=1.0),
                            Layer("II", "triangular", a=5.0, angle=15.0, amplitude=0.62)],
                           order=order, beta=0.32, gamma=1.0, z=z)


def test_simulation_matches_low_level_engine():
    """simulate == MultiLattice.compute_spectrum with the exponential law, evaluated on the same pixel centres."""
    sim = fig1(z=1.5).simulate(size=50.0, pixels=64, normalize=False)
    ml = MultiLattice([Lattice2D("triangular", a=6.0, alpha=0.0), Lattice2D("triangular", a=5.0, alpha=15.0)],
                      intensity=[1.0, 0.62])
    s, c = exponential_coefficients(0.32, 1.0, 3)
    spec = ml.compute_spectrum(order=3, self_factors=s, cross_factors=c, z_tip=1.5, cross_weights="multinomial")
    x = (np.arange(64) - 31.5) * 50.0 / 64
    np.testing.assert_allclose(sim.image, spec.evaluate(x, x), atol=1e-10)
    assert sim.dx == pytest.approx(50.0 / 64)
    assert sim.size == pytest.approx(50.0)


def test_normalized_image_and_extent():
    sim = fig1().simulate(size=40.0, pixels=32)
    assert sim.image.min() == pytest.approx(0.0) and sim.image.max() == pytest.approx(1.0)
    assert sim.extent == pytest.approx((-20.0, 20.0, -20.0, 20.0))


def test_moire_peak_label_and_period():
    """The longest second-order cross peak is g_I - g_II, with the moire period of the Fig. 1 bilayer (14.9 A)."""
    table = fig1().harmonics()
    moire = max(table.filter(kind="cross", order=2), key=lambda r: r["period"])
    assert moire["period"] == pytest.approx(14.89, abs=0.02)
    assert set(moire["layers"]) == {"I", "II"}
    first = table.filter(kind="first order")
    assert {r["layers"] for r in first} == {("I",), ("II",)}
    assert len(first) == 6                                   # three +-q pairs per triangular lattice
    period_I = [r["period"] for r in first if r["layers"] == ("I",)]
    assert period_I[0] == pytest.approx(6.0 * np.sqrt(3) / 2)


def test_gamma_zero_removes_cross_terms():
    table = fig1().copy(gamma=0.0).harmonics(min_amplitude=1e-9)
    assert all(r["kind"] != "cross" for r in table)


def test_vacuum_decay_damps_large_q_more():
    flat, damped = fig1(z=0.0).harmonics(), fig1(z=3.0).harmonics()
    def amp(table, kind):
        return max(r["amplitude"] for r in table if r["kind"] == kind)
    # relative to the first-order peaks, the moire (small q) gains when z grows
    moire0 = max(r["amplitude"] for r in flat.filter(kind="cross", order=2) if r["period"] > 14)
    moire3 = max(r["amplitude"] for r in damped.filter(kind="cross", order=2) if r["period"] > 14)
    assert moire3 > moire0
    assert amp(damped, "self harmonic") < amp(flat, "self harmonic")


def test_superstructure_follows_parent():
    tase2 = Layer("TaSe2", "triangular", a=3.48, angle=10.0)
    cdw = Layer.superstructure(tase2, kind="sqrt13", name="CDW")
    system = Heterostructure([tase2, cdw])
    a, _, angle = system.geometry("CDW")
    assert a == pytest.approx(3.48 * np.sqrt(13))
    assert angle == pytest.approx(10.0 + 13.897886, abs=1e-5)
    system.layer("TaSe2").angle = 20.0
    assert system.geometry("CDW")[2] == pytest.approx(20.0 + 13.897886, abs=1e-5)
    mirrored = Layer.superstructure(tase2, kind="sqrt13", name="CDW", mirror=True)
    assert Heterostructure([tase2, mirrored]).geometry("CDW")[2] == pytest.approx(20.0 - 13.897886, abs=1e-5)


def test_material_layer_and_errors():
    hopg = Layer.from_material("graphite", name="HOPG")
    assert hopg.lattice_type == "honeycomb" and hopg.a == pytest.approx(2.461)
    assert Layer.from_material("NiBr2", a=3.36).a == pytest.approx(3.36)
    with pytest.raises(KeyError):
        Layer.from_material("unobtainium")
    with pytest.raises(ValueError):
        Layer("x", "hexagonal-ish", a=1.0)
    with pytest.raises(ValueError):
        Heterostructure([Layer("A", a=3.0), Layer("A", a=4.0)])
    with pytest.raises(ValueError):
        Heterostructure([Layer.superstructure("missing", kind="3x3", name="CDW")])


def test_system_file_roundtrip(tmp_path):
    system = fig1(z=2.0)
    system.layers.append(Layer.superstructure("I", kind="sqrt3", name="CDW", amplitude=0.3))
    system.layers.append(Layer.stripe(20.0, angle=30.0, amplitude=0.1))
    for ext in ("yaml", "json"):
        path = str(tmp_path / f"system.{ext}")
        system.save(path)
        back = Heterostructure.from_file(path)
        assert [l.name for l in back.layers] == ["I", "II", "CDW", "stripe"]
        assert back.z == pytest.approx(2.0) and back.beta == pytest.approx(0.32)
        np.testing.assert_allclose(back.simulate(30.0, 32).image, system.simulate(30.0, 32).image, atol=1e-12)


def test_system_file_with_material_and_model(tmp_path):
    path = tmp_path / "s.yaml"
    path.write_text("name: test\nlayers:\n  - {name: HOPG, material: graphite, angle: 11}\n"
                    "  - {name: NiBr2, material: NiBr2, a: 3.36, angle: 6.6, amplitude: 0.5}\n"
                    "model: {order: 2, beta: 2.0, z: 1.0}\nimage: {size: 50, pixels: 64}\n")
    system = Heterostructure.from_file(str(path))
    assert system.order == 2 and system.layer("NiBr2").a == pytest.approx(3.36)
    assert system.image_settings == {"size": 50, "pixels": 64}
    path.write_text("layers:\n  - {name: A, a: 3}\nmodel: {orders: 3}\n")
    with pytest.raises(ValueError, match="unknown model parameters"):
        Heterostructure.from_file(str(path))


def test_from_fit_reproduces_shifts_and_drift(tmp_path):
    fit = {"lattices": {"I": {"type": "triangular", "a": 6.0, "angle": 0.0, "amplitude": 1.0},
                        "II": {"type": "triangular", "a": 5.0, "angle": 15.0, "amplitude": 0.62}},
           "s": [1.0, 0.16, 0.017], "c": [0.0, 0.16, 0.017], "beta": 0.32, "gamma": 1.0, "z": 0.5,
           "frac": [[0.1, 0.2], [0.3, 0.4]], "drift": [0.02, -0.01]}
    path = tmp_path / "fit.json"
    path.write_text(json.dumps(fit))
    system = Heterostructure.from_fit(str(path))
    assert system.order == 3
    plain = system.copy(shifts=None, drift=None)
    a, b = system.simulate(30.0, 48).image, plain.simulate(30.0, 48).image
    assert not np.allclose(a, b)                                 # registry and drift change the image
    # the drift maps every wavevector q -> M^T q
    M = np.array([[1.02, -0.01], [-0.01, 0.98]])
    np.testing.assert_allclose(system.spectrum().q, plain.spectrum().q @ M, atol=1e-12)


def test_summary_mentions_twist_and_moire():
    text = fig1().summary()
    assert "II rotated by +15.000 deg relative to I" in text and "14.89 A" in text


def test_table_text_and_csv(tmp_path):
    table = fig1().harmonics()
    assert "first order" in table.to_text(5)
    path = table.to_csv(str(tmp_path / "h.csv"))
    lines = open(path).read().splitlines()
    assert lines[0].startswith("kx_1/A") and len(lines) == len(table) + 1


def test_system_file_validation(tmp_path):
    path = tmp_path / "s.yaml"
    for text, message in [("layers:\n  - {name: A, a: 3.36, angel: 5}\n", "unknown key"),
                          ("layers:\n  - {name: A, a: 3.36}\nmodle: {z: 2}\n", "unknown section"),
                          ("layers:\n  - name: A\n    a: 3,36\n", "decimal point"),
                          ("layers:\n  - {name: A, a: 3,36}\n", "decimal comma"),
                          ("layers:\n  - {name: A, a: 3.36}\nimage: {sizes: 3}\n", "unknown image settings")]:
        path.write_text(text)
        with pytest.raises(ValueError, match=message):
            Heterostructure.from_file(str(path))


def test_moire_period_and_row_spacing():
    from mylattice.heterostructure import Heterostructure, Layer, lattice_constant_of_peak, moire
    import numpy as np
    tbg = Heterostructure([Layer("top", "honeycomb", a=2.461, angle=1.1), Layer("bottom", "honeycomb", a=2.461)])
    info = moire(tbg, "bottom", "top")
    expected = 2.461 / (2 * np.sin(np.radians(1.1) / 2))          # 128 A: the moire of 1.1 deg twisted graphene
    assert info["lattice_constant"] == pytest.approx(expected, rel=1e-6)
    assert info["period"] == pytest.approx(expected * np.sqrt(3) / 2, rel=1e-6)    # where its FFT peak is
    assert "moire period (lattice constant)" in tbg.summary()
    assert lattice_constant_of_peak("honeycomb", 2.461 * np.sqrt(3) / 2) == pytest.approx(2.461)
    assert lattice_constant_of_peak("stripe", 26.6) == pytest.approx(26.6)
