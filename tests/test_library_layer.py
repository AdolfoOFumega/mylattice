"""Library layer for the GUI and notebooks (no torch): structure cache, fast previews, exports, scan files,
network registry and training-config builder."""
import json
import os
import sys
import zlib

import numpy as np
import pytest

from mylattice import Heterostructure, Layer, MultiLattice
from mylattice.io import CREATEC_HEADER_BYTES, STMImage, open_scan, to_grid

from test_analysis import _write_sxm


def nibr2():
    return Heterostructure([Layer.from_material("graphite", name="HOPG", angle=11.2, amplitude=0.45),
                            Layer.from_material("NiBr2", a=3.36, angle=6.6),
                            Layer.stripe(26.6, angle=64.4, amplitude=0.05)], order=3, beta=6.0, gamma=1.1, z=4.0,
                           name="NiBr2/HOPG")


def snte():
    nb = Layer.from_material("NbSe2", angle=13.5, amplitude=0.2)
    return Heterostructure([Layer("SnTe", "rectangular", a=4.31, b=4.48, angle=87.4),
                            nb, Layer.superstructure(nb, scale=3 * np.sqrt(3) / 2, rotation=30, lattice_type="stripe",
                                                     name="CDW", amplitude=0.03)],
                           order=4, beta=5.5, gamma=0.41, z=1.9, name="SnTe/NbSe2")


# ------------------------------------------------------------------ simulator


def test_structure_is_shared_between_systems():
    a, b = nibr2(), nibr2()
    b.layers[0].angle += 3.0
    sa = a.multilattice().harmonic_structure(3)
    sb = b.multilattice().harmonic_structure(3)
    assert sa is sb                                     # module-level cache: no rebuild for new angles


def test_preview_settings_are_close_to_exact():
    system = snte()
    exact = system.simulate(120, 96).image
    fast = system.simulate(120, 96, prune_tol=1e-4, single_precision=True).image
    assert np.abs(fast - exact).max() < 3e-3


def test_merge_does_not_change_the_image():
    system = snte()
    x = np.linspace(-30, 30, 40)
    spec = system.spectrum()
    np.testing.assert_allclose(spec.evaluate(x, x, merge=True), spec.evaluate(x, x), atol=1e-10)


def test_peaks_table():
    system = nibr2()
    p = system.peaks(min_amplitude=0.01)
    assert p["amplitude"][0] == pytest.approx(1.0)
    assert set(p["kind"]) <= {"first order", "self harmonic", "cross"}
    assert (p["order"][p["kind"] == "first order"] == 1).all()
    assert p["q"].shape == (len(p["amplitude"]), 2)


def test_yaml_and_python_exports_round_trip(tmp_path):
    system = snte()
    path = tmp_path / "s.yaml"
    path.write_text(system.to_yaml(image={"size": 120.0, "pixels": 96}))
    back = Heterostructure.from_file(str(path))
    assert back.image_settings == {"size": 120.0, "pixels": 96}
    np.testing.assert_allclose(back.simulate(60, 32).image, system.simulate(60, 32).image, atol=1e-6)
    script = system.to_python(size=60, pixels=32)
    namespace = {}
    exec(compile(script.replace("sim.plot(path='simulation.png')", "pass"), "generated", "exec"), namespace)
    np.testing.assert_allclose(namespace["sim"].image, system.simulate(60, 32).image, atol=1e-6)


def test_figures_without_pyplot_keep_the_backend():
    import matplotlib
    from mylattice.plotting import plot_simulation
    backend = matplotlib.get_backend()
    fig = plot_simulation(nibr2().simulate(80, 64), pyplot=False)
    assert fig.__class__.__name__ == "Figure" and matplotlib.get_backend() == backend


# ------------------------------------------------------------------ scan files


def _createc(version, channels, rotation=30.0, header_extra=()):
    n_ch, ny, nx = channels.shape
    first = {1: "[Parameter]", 2: "[Paramet32]", 3: "[Paramco32]"}[version]
    lines = [first, "DAC-Type=20bit", "Delta X / Delta X [Dac]=100", "Delta Y / Delta Y [Dac]=100",
             f"Num.X / Num.X={nx}", f"Num.Y / Num.Y={ny}", "GainX / GainX=10", "GainY / GainY=10", "GainZ / GainZ=10",
             "Xpiezoconst / Xpiezoconst= 50.0", "YPiezoconst / YPiezoconst= 50.0", "ZPiezoconst / ZPiezoconst= 8.0",
             f"Channels / Channels={n_ch}", "Channelselectval / Channelselectval=3", f"Rotation / Rotation={rotation}",
             "Biasvolt[mV]=20.00", "FBLogIset=200.000", *header_extra, ""]
    header = "\r\n".join(lines).encode("latin-1")
    header = header + b"\x00" * (CREATEC_HEADER_BYTES - len(header))
    if version == 1:
        body = b"\x00\x00" + channels.astype("<i2").tobytes()
    elif version == 2:
        body = np.concatenate([[0.0], channels.ravel()]).astype("<f4").tobytes()
    else:
        body = zlib.compress(b"\x00" * 4 + channels.astype("<f4").tobytes())
    return header + body


@pytest.mark.parametrize("version", [1, 2, 3])
def test_createc_versions_from_bytes(version):
    rng = np.random.default_rng(version)
    ch = np.round(rng.normal(size=(2, 12, 16)) * 100)
    scan = open_scan(_createc(version, ch), filename="scan.dat")
    assert scan.kind == "createc" and scan.labels == ["Topography (Z)", "Current"]
    assert scan.meta["scan_rotation_deg"] == 30.0 and scan.meta["bias_mV"] == 20.0
    image = scan.image("Current")
    np.testing.assert_allclose(image.data, ch[1][::-1], atol=1e-3)            # origin upper -> y upward
    z = scan.image(0, physical_units=True)
    assert z.meta["unit"] == "A"
    np.testing.assert_allclose(z.data, ch[0][::-1] * 8.0 * 10 * 20 / 2 ** 20, rtol=1e-5)
    assert image.dx == pytest.approx(scan.size_A / 16)


def test_createc_size_from_length_line():
    ch = np.zeros((1, 8, 8))
    scan = open_scan(_createc(2, ch, header_extra=["Length x[A]=123.5"]), filename="scan.dat")
    assert scan.size_A == pytest.approx(123.5)


def test_nanonis_from_bytes_and_channels(tmp_path):
    rng = np.random.default_rng(1)
    z = rng.normal(size=(6, 8))
    path = tmp_path / "scan.sxm"
    _write_sxm(str(path), [("Z", (z, z[:, ::-1])), ("Current", (z, z[:, ::-1]))], 8, 6, 3.5e-8, "up")
    scan = open_scan(path.read_bytes(), filename="scan.sxm")
    assert scan.labels == ["Z forward", "Z backward", "Current forward", "Current backward"]
    assert scan.channel_index("z") == 0 and scan.channel_index("Current backward") == 3
    np.testing.assert_allclose(scan.image("Z").data, z.astype(np.float32))
    assert scan.image("Z", physical_units=True).meta["unit"] == "A"
    with pytest.raises(ValueError, match="available"):
        scan.image("LI Demod 1 X")


def test_to_grid_center():
    class G:                                           # stand-in for mylattice.ml Grid (no torch here)
        def __init__(self, n, dx):
            self.n, self.dx, self.size = n, dx, n * dx
    y, x = np.mgrid[0:64, 0:64]
    image = STMImage(x.astype(float), 1.0)              # value = column index
    centre = to_grid(image, G(16, 1.0))
    shifted = to_grid(image, G(16, 1.0), center=(10.0, 0.0))
    np.testing.assert_allclose(shifted - centre, 10.0, atol=1e-6)
    with pytest.raises(ValueError, match="field of view"):
        to_grid(image, G(80, 1.0))
    with pytest.raises(ValueError, match="leaves the image"):
        to_grid(image, G(16, 1.0), center=(30.0, 0.0))


# ------------------------------------------------------------------ builder and registry (torch-free)


def test_training_config_validates_and_matches_the_structure():
    from mylattice.ml.builder import cost, training_config
    from mylattice.ml.config import MLConfig
    system = snte()
    raw = training_config(system, size=120.0, preset="quick", name="snte_test")
    cfg = MLConfig(raw)
    assert cfg.system.reference == "SnTe" and cfg.system.lattice("CDW").tie["to"] == "NbSe2"
    assert raw["train"]["steps"] == 30000 and raw["model"]["preset"] == "small"
    assert raw["image"]["pixel_size"] == pytest.approx(120.0 / 256)
    assert cost(raw) == len(MultiLattice(cfg.system.templates()).harmonic_structure(4).keys)


def _fake_network(folder, system, size=100.0, name="net"):
    import yaml
    from mylattice.ml.builder import training_config
    raw = training_config(system, size=size, name=name)
    run = folder / name
    run.mkdir(parents=True)
    (run / "config.yaml").write_text(yaml.safe_dump(raw, sort_keys=False))
    (run / "best.pt").write_bytes(b"not a real checkpoint")
    return run


def test_default_network_folders_and_an_unpacked_release(tmp_path, monkeypatch):
    import shutil
    import platformdirs
    from mylattice.ml import networks
    monkeypatch.setattr(platformdirs, "user_documents_dir", lambda *a, **k: str(tmp_path / "Documents"))
    monkeypatch.setattr(platformdirs, "user_data_dir", lambda *a, **k: str(tmp_path / "data"))
    monkeypatch.delenv("MYLATTICE_NETWORKS", raising=False)
    folders = networks.default_folders()
    docs = str(tmp_path / "Documents" / "mylattice" / "networks")
    assert folders[0] == docs and folders[1].startswith(str(tmp_path / "data"))
    assert all(os.path.isdir(f) for f in folders[2:])          # the checkout folder only when it exists
    # the paper networks unpacked into Documents/mylattice/networks, in their own folder (as from the zip)
    release = tmp_path / "Documents" / "mylattice" / "networks" / "mylattice_paper_networks"
    run = _fake_network(tmp_path / "build", nibr2(), size=100.0, name="nibr2_net")
    (release / "runs" / "nibr2_net").mkdir(parents=True)
    shutil.copy(run / "config.yaml", release / "nibr2_net.yaml")
    shutil.copy(run / "best.pt", release / "runs" / "nibr2_net" / "best.pt")
    (release / "manifest.json").write_text(json.dumps({"networks": [
        {"name": "nibr2_net", "config": "nibr2_net.yaml", "file": "runs/nibr2_net/best.pt"}]}))
    found = networks.scan()
    assert [(n.name, n.source) for n in found] == [("nibr2_net", "release")]


def test_registry_scans_and_checks(tmp_path):
    from mylattice.ml.networks import check, scan
    _fake_network(tmp_path, nibr2(), size=100.0, name="nibr2_net")
    nets = scan([str(tmp_path)])
    assert [n.name for n in nets] == ["nibr2_net"] and nets[0].field_of_view == pytest.approx(100.0)
    small = STMImage(np.zeros((64, 64)), 1.0)            # 64 A < 100 A
    big = STMImage(np.zeros((256, 256)), 0.4)
    assert check(nets[0], image=small).level == "error"
    ok = check(nets[0], image=big, system=nibr2())
    assert ok.usable and ok.mapping == {"HOPG": "HOPG", "NiBr2": "NiBr2", "stripe": "stripe"}
    permuted = nibr2()
    permuted.layers = permuted.layers[::-1]
    for layer in permuted.layers:
        layer.name = layer.name.lower()
    m = check(nets[0], system=permuted)
    assert m.usable and m.mapping == {"HOPG": "hopg", "NiBr2": "nibr2", "stripe": "stripe"}
    assert check(nets[0], system=snte()).level == "error"


def test_registry_and_builder_import_without_torch():
    import subprocess
    code = ("import sys; sys.modules['torch'] = None\n"
            "import mylattice.ml.networks, mylattice.ml.builder, mylattice.ml.defaults\n"
            "print('ok')")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": os.path.join(os.path.dirname(os.path.dirname(
                             os.path.abspath(__file__))), "src")})
    assert out.stdout.strip() == "ok", out.stderr


def test_materials_have_their_polytype_and_old_names_still_work():
    from mylattice.materials import ALIASES, MATERIALS, get_material, resolve
    for name, e in MATERIALS.items():                     # every dichalcogenide entry names its polytype
        if "-" in name and name.split("-")[0].endswith(("S2", "Se2", "Te2")):
            assert e.get("phase") == name.split("-", 1)[1], name
    assert get_material("NbSe2")["name"] == "NbSe2-1H" and get_material("NbSe2")["a"] == 3.44
    assert get_material("TaS2-2H")["name"] == "TaS2-1H" and get_material("tase2-1t")["cdw"] == "sqrt13"
    assert get_material("WTe2")["lattice_type"] == "rectangular"
    assert all(resolve(k) == v for k, v in ALIASES.items())
    with pytest.raises(KeyError, match="several polytypes"):
        get_material("TaS2")
    layer = Layer.from_material("NbSe2", angle=3.0)
    assert layer.material == "NbSe2-1H" and Layer.from_dict(layer.to_dict()).a == layer.a


def test_circle_colours_are_distinct_and_never_grey_black_or_white():
    import itertools
    from matplotlib.colors import to_rgb
    from mylattice.plotting import MEASURED_COLOR, _lab, group_colors
    names = [f"L{i}" for i in range(7)]
    groups = [f"g1 {n}" for n in names] + ["g1 L0+L1"] + [f"g{o}" for o in range(2, 11)]
    colors = group_colors(groups, names)
    assert set(colors) == set(groups)
    for c in colors.values():
        rgb = to_rgb(c)
        assert max(rgb) - min(rgb) > 0.25, c                 # saturated: not grey, black or white
    for a, b in itertools.combinations(list(colors.values()) + [MEASURED_COLOR], 2):
        assert np.linalg.norm(_lab(a) - _lab(b)) >= 30.0 - 1e-9, (a, b)
    # the colours of the paper for the usual systems: red, blue, cyan per layer, g2 green, g3 yellow
    usual = group_colors(["g1 HOPG", "g1 NiBr2", "g1 stripe", "g2", "g3"], ["HOPG", "NiBr2", "stripe"])
    assert list(usual.values()) == ["#e8202a", "#2a7fe8", "#16b6d6", "#21b021", "#e8b400"]


def test_superstructure_peaks_are_their_own_and_every_group_has_a_colour():
    from mylattice.examples import load_system
    pytest.importorskip("panel")
    from mylattice.gui.state import first_order_kmax
    from mylattice.gui.views import system_groups
    s, st = load_system("tase2_hopg")
    kmax = min(np.pi / (st["size"] / st["pixels"]), 1.3 * first_order_kmax(s))
    groups = system_groups(s, s.peaks(min_amplitude=0.005, max_q=kmax), kmax)
    assert all(not (g == "g1" or (g.startswith("g1 ") and not g[3:])) for g in groups)
    assert "g1 CDW" in groups                                 # the CDW's own peaks, not "TaSe2+CDW"
    assert len({g["color"] for g in groups.values()}) == len(groups)
    p = s.peaks(min_amplitude=0.01, max_q=kmax)                # the fast table agrees with harmonics()
    first = p["order"] == 1
    assert set(p["lattice_mask"][first]) == {0b100} and set(p["kind"][p["order"] == 2]) <= {"self harmonic", "cross"}
