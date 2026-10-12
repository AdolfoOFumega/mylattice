"""Measured-image tools: loaders (text matrix, Nanonis .sxm), peak finding, assignment, search, comparison."""
import os

import numpy as np
import pytest

from mylattice import Heterostructure, Layer, analysis
from mylattice.io import read_nanonis_sxm, load_image


def nibr2_like():
    return Heterostructure([Layer.from_material("graphite", name="HOPG", angle=11.2, amplitude=0.45),
                            Layer("NiBr2", "triangular", a=3.36, angle=6.6, amplitude=1.0)],
                           order=3, beta=4.0, gamma=1.0, z=3.0, name="test")


def measurement(system, tmp_path, noise=0.15, seed=0, size=100.0, pixels=200):
    """Synthetic measured image saved as a Gwyddion-style text matrix (top row first, '# Width:' header)."""
    img = system.simulate(size=size, pixels=pixels).image
    img = img + noise * img.std() * np.random.default_rng(seed).normal(size=img.shape)
    path = tmp_path / "scan.txt"
    with open(path, "w") as f:
        f.write(f"# Channel: Z\n# Width: {size / 10:.4f} nm\n# Height: {size / 10:.4f} nm\n")
        np.savetxt(f, img[::-1], fmt="%.6g")
    return str(path), img


def test_text_matrix_loader(tmp_path):
    path, img = measurement(nibr2_like(), tmp_path)
    image = analysis.load(path)
    assert image.dx == pytest.approx(0.5)
    np.testing.assert_allclose(image.data, img, atol=1e-5)          # back to row 0 at the bottom
    with open(path) as f:
        rows = [line for line in f if not line.startswith("#")]
    bare = tmp_path / "bare.asc"
    bare.write_text("".join(rows))
    with pytest.raises(ValueError, match="--size"):
        analysis.load(str(bare))
    assert analysis.load(str(bare), size=50.0).dx == pytest.approx(0.25)


def _write_sxm(path, channels, nx, ny, width_m, scan_dir="up"):
    header = (":NANONIS_VERSION:\n2\n:SCAN_PIXELS:\n       %d       %d\n:SCAN_RANGE:\n %e %e\n:SCAN_DIR:\n%s\n"
              ":BIAS:\n-1.870E-1\n:DATA_INFO:\n\tChannel\tName\tUnit\tDirection\tCalibration\tOffset\n"
              % (nx, ny, width_m, width_m, scan_dir))
    for i, (name, _) in enumerate(channels):
        header += f"\t{14 + i}\t{name}\tm\tboth\t1.000E+0\t0.000E+0\n"
    header += "\n:SCANIT_END:\n\n\n"
    body = b""
    for _, (fwd, bwd_scan_order) in channels:
        body += fwd.astype(">f4").tobytes() + bwd_scan_order.astype(">f4").tobytes()
    with open(path, "wb") as f:
        f.write(header.encode("latin-1") + b"\x1a\x04" + body)


def test_nanonis_sxm_reader(tmp_path):
    rng = np.random.default_rng(1)
    ny, nx = 6, 8
    z_fwd = rng.normal(size=(ny, nx))                       # first stored line = first scanned line
    z_bwd = z_fwd[:, ::-1] + 0.01                           # backward stored right to left
    cur = rng.normal(size=(ny, nx))
    path = str(tmp_path / "scan.sxm")
    _write_sxm(path, [("Z", (z_fwd, z_bwd)), ("Current", (cur, cur[:, ::-1]))], nx, ny, 3.5e-8, "up")
    sxm = read_nanonis_sxm(path)
    assert [(c["name"], c["direction"]) for c in sxm["channels"]] == [
        ("Z", "forward"), ("Z", "backward"), ("Current", "forward"), ("Current", "backward")]
    assert sxm["size_A"][0] == pytest.approx(350.0) and sxm["bias_mV"] == pytest.approx(-187.0)
    np.testing.assert_allclose(sxm["channels"][0]["data"], z_fwd.astype(np.float32))      # 'up': y upward as stored
    np.testing.assert_allclose(sxm["channels"][1]["data"], (z_fwd + 0.01).astype(np.float32), atol=1e-6)
    image = load_image(path, channel="Z backward")
    assert image.dx == pytest.approx(350.0 / nx)
    np.testing.assert_allclose(image.data, (z_fwd + 0.01).astype(np.float32), atol=1e-6)
    _write_sxm(path, [("Z", (z_fwd, z_bwd))], nx, ny, 3.5e-8, "down")
    np.testing.assert_allclose(load_image(path, channel=0).data, z_fwd[::-1].astype(np.float32))
    with pytest.raises(ValueError, match="available"):
        load_image(path, channel="LI Demod 1 X")


def test_find_and_assign_peaks(tmp_path):
    system = nibr2_like()
    path, _ = measurement(system, tmp_path)
    image = analysis.load(path)
    peaks = analysis.find_peaks(image)
    assert len(peaks) >= 6
    assert "hexagonal" in peaks.to_text(lattice_columns=True)
    sim = system.simulate(size=100.0, pixels=200)
    assignments = analysis.assign_peaks(peaks, sim.harmonics())
    assert all(a["label"] != "unassigned" for a in assignments)
    nibr2 = [a for a in assignments if a["kind"] == "first order" and a["layers"] == "NiBr2"]
    assert len(nibr2) == 3                                           # the three +-g pairs of NiBr2
    assert all(abs(a["period"] - 3.36 * np.sqrt(3) / 2) < 0.03 for a in nibr2)
    moire = [a for a in assignments if a["kind"] == "cross" and a["order"] == 2]
    assert moire and all(set(a["layers"].split("+")) == {"HOPG", "NiBr2"} for a in moire)


def test_search_finds_hidden_layer(tmp_path):
    system = nibr2_like()
    path, _ = measurement(system, tmp_path)
    image = analysis.load(path)
    guess = system.copy()
    guess.layer("HOPG").angle = 0.0
    best = analysis.search_layer(image, guess, "HOPG", angles=np.arange(0, 60, 0.2))
    assert abs((best[0]["angle"] - 11.2 + 30) % 60 - 30) < 0.5


def test_compare_writes_outputs(tmp_path):
    system = nibr2_like()
    path, _ = measurement(system, tmp_path)
    out = str(tmp_path / "cmp")
    result = analysis.compare(analysis.load(path), system, out=out)
    for name in ("comparison.png", "assignment.csv", "measured_peaks.csv", "simulation_system.yaml"):
        assert os.path.exists(os.path.join(out, name))
    assert result["simulation"].image.shape == (200, 200)


@pytest.mark.parametrize("width, unit", [("12.75", "nm"), ("0.01275", "µm"), ("0.01275", "μm"),
                                         ("127.5", "Å"), ("127.5", "A")])
def test_text_matrix_units(tmp_path, width, unit):
    path = tmp_path / "m.txt"
    path.write_text(f"# Width: {width} {unit}\n1 2\n3 4\n", encoding="utf-8")
    assert analysis.load(str(path)).dx == pytest.approx(127.5 / 2)


def test_text_matrix_unknown_unit(tmp_path):
    path = tmp_path / "m.txt"
    path.write_text("# Width: 12 furlongs\n1 2\n3 4\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown unit"):
        analysis.load(str(path))


def test_peak_angles_match_wavevectors(tmp_path):
    path, _ = measurement(nibr2_like(), tmp_path)
    for p in analysis.find_peaks(analysis.load(path)):
        assert p["ky"] >= 0
        assert p["angle"] == pytest.approx(np.degrees(np.arctan2(p["ky"], p["kx"])) % 180.0, abs=1e-6)
    for h in nibr2_like().harmonics():
        assert h["angle"] == pytest.approx(np.degrees(np.arctan2(h["ky"], h["kx"])), abs=1e-6)
