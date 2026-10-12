"""Createc .dat reader: header parsing, channels, nominal size, load_image."""
import numpy as np
import pytest

pytest.importorskip("torch")
from mylattice.ml.io import CREATEC_HEADER_BYTES, load_image, read_createc_dat  # noqa: E402


def _write_dat(path, channels):
    n_ch, ny, nx = channels.shape
    header = "\r\n".join(["[Paramet32]", "DAC-Type=20bit", "Delta X / Delta X [Dac]=157", "Delta Y / Delta Y [Dac]=157",
                          f"Num.X / Num.X={nx}", f"Num.Y / Num.Y={ny}", "GainX / GainX=10", "GainY / GainY=10",
                          "Xpiezoconst / Xpiezoconst= 49.53", "YPiezoconst / YPiezoconst= 49.53",
                          "BiasVoltage / BiasVolt.[mV]=-187.00", "FBLogIset=400.00000534", "memo:0=", ""]).encode("latin-1")
    header = header + b"\x00" * (CREATEC_HEADER_BYTES - 4 - len(header)) + b"DATA"
    body = np.concatenate([[0.0], channels.ravel()]).astype("<f4").tobytes()
    path.write_bytes(header + body + np.zeros(10, "<f4").tobytes())


def test_createc_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    ch = rng.normal(size=(3, 16, 16))
    f = tmp_path / "scan.dat"
    _write_dat(f, ch)
    dat = read_createc_dat(str(f))
    assert dat["channels"].shape == (3, 16, 16)
    assert np.allclose(dat["channels"], ch.astype(np.float32))
    assert dat["bias_mV"] == -187.0 and dat["setpoint_pA"] == pytest.approx(400.0)
    size = 16 * 157 * 49.53 * 10 * 20 / 2 ** 20
    assert dat["size_A"][0] == pytest.approx(size)
    img = load_image(str(f), channel=2)
    assert img.dx == pytest.approx(size / 16)
    assert np.allclose(img.data, ch[2][::-1].astype(np.float32))   # origin upper -> y upward
    assert load_image(str(f), scan_size=32.0, channel=1).dx == pytest.approx(2.0)
