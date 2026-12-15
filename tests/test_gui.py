"""GUI (Panel) without a browser: pages, state changes, rendering, help on every control, server start."""
import asyncio
import os
import socket
import subprocess
import sys
import time
import urllib.request

import numpy as np
import pytest

pn = pytest.importorskip("panel")

from mylattice import Layer  # noqa: E402
from mylattice.examples import load_system  # noqa: E402
from mylattice.gui.app import App  # noqa: E402
from mylattice.gui.pages.inference import _w, system_of_network  # noqa: E402
from mylattice.gui.workers import LatestOnly  # noqa: E402
from mylattice.io import STMImage, open_scan  # noqa: E402

from test_analysis import _write_sxm  # noqa: E402


@pytest.fixture
def fresh(tmp_path, monkeypatch):
    """A new session (one triangular lattice)."""
    import platformdirs                                                    # keep the user's GUI settings untouched
    monkeypatch.setattr(platformdirs, "user_config_dir", lambda *a, **k: str(tmp_path / "config"))
    monkeypatch.setattr(platformdirs, "user_data_dir", lambda *a, **k: str(tmp_path / "data"))
    monkeypatch.setattr(platformdirs, "user_documents_dir", lambda *a, **k: str(tmp_path / "Documents"))
    return App()


@pytest.fixture
def app(fresh):
    """A session with the NiBr2/HOPG example loaded (as with the Load example button)."""
    _w(fresh.system.preset).value = "nibr2_hopg"
    fresh.system._on_preset(None)
    return fresh


def test_peak_tables_give_row_spacing_and_lattice_constant(app):
    from mylattice.gui.pages.explore import LATTICE_CONSTANT, ROW_SPACING, pair_readout
    s = app.state
    r = app.explore.static_runner.run_now((s.system.copy(), s.size, s.pixels, False))
    table = app.explore.table.object
    first = table[(table["order"] == 1) & (table["origin"].str.startswith("NiBr2"))].iloc[0]
    assert first[LATTICE_CONSTANT] == pytest.approx(first[ROW_SPACING] * 2 / np.sqrt(3), abs=2e-3)
    assert first[LATTICE_CONSTANT] == pytest.approx(s.system.layer("NiBr2").a, abs=2e-3)
    assert "moiré period" in pair_readout(r["system"]) and "row spacing" in pair_readout(r["system"])
    circles = app.explore.static_maps.fft.groups["g1 NiBr2"][0].data        # the hover of the FFT circles
    a = float(circles["a"][0].split()[0])
    assert a == pytest.approx(s.system.layer("NiBr2").a, abs=2e-3) and circles["period"][0] < a


def test_a_new_session_starts_with_one_triangular_lattice(fresh):
    s = fresh.state.system
    assert [(l.name, l.lattice_type, l.a) for l in s.layers] == [("lattice", "triangular", 3.0)]
    r = fresh.explore.static_runner.run_now((s.copy(), fresh.state.size, fresh.state.pixels, False))
    assert r["image"].shape == (fresh.state.pixels, fresh.state.pixels)
    assert set(fresh.explore.static_maps.fft.groups) <= {"g1 lattice", "g2", "g3"}       # nothing of an example
    assert fresh.state.effective_kmax() > 1.73 * 2.418                     # the higher-order Bragg peaks are shown
    fresh.system.remove_editor(fresh.system.editors[0])                    # the last layer stays
    assert len(fresh.state.system.layers) == 1


def _widgets(obj, out):
    """All widgets inside a Panel layout, with whether they carry a help text."""
    if isinstance(obj, pn.widgets.Widget):
        out.append(obj)
        return
    for child in getattr(obj, "objects", []) or []:
        _widgets(child, out)
    if isinstance(obj, pn.Card):
        for child in obj.objects:
            _widgets(child, out)


def test_every_input_has_help(app):
    widgets = []
    for view in (app.system.view, app.explore.view, app.inference.view):
        _widgets(view, widgets)
    inputs = [w for w in widgets if not isinstance(w, (pn.widgets.TooltipIcon, pn.widgets.Player))
              and not w.__class__.__module__.startswith("panel.widgets.indicators")
              and w.__class__.__name__ not in ("Tabs", "Progress")]
    missing = [f"{w.__class__.__name__} {getattr(w, 'name', '')}" for w in inputs
               if not getattr(w, "_mylattice_help", None) and not getattr(w, "description", None)
               and not w.name.startswith("A ")]
    assert not missing, missing


def test_static_render_and_harmonics(app):
    s = app.state
    r = app.explore.static_runner.run_now((s.system.copy(), s.size, s.pixels, False))
    assert r["image"].shape == (s.pixels, s.pixels)
    groups = app.explore.static_maps.fft.groups
    assert {"g1 HOPG", "g1 NiBr2", "g2"} <= set(groups)
    assert len(groups["g1 NiBr2"][0].data["x"]) == 6                    # +-q of the three first-order peaks
    assert len(app.explore.table.object) > 10


def test_explore_angle_updates_system_and_editors(app):
    app.explore.angle_widgets["HOPG"].value = 15.0
    assert app.state.system.layer("HOPG").angle == 15.0
    editor = next(e for e in app.system.editors if e.value("name") == "HOPG")
    assert editor.value("angle") == 15.0


def test_rotate_together_keeps_the_relative_angle(app):
    page, s = app.explore, app.state
    hopg, nibr2 = s.system.layer("HOPG").angle, s.system.layer("NiBr2").angle
    _w(page.link).value = ["HOPG", "NiBr2"]
    page.angle_widgets["HOPG"].value = hopg + 2.0                         # static view
    assert s.system.layer("NiBr2").angle == pytest.approx(nibr2 + 2.0)
    assert page.angle_widgets["NiBr2"].value == pytest.approx(nibr2 + 2.0)
    _w(page.dyn_layer).value = "NiBr2"                                   # dynamic view
    page._reset_dyn_slider()
    _w(page.dyn_angle).value = s.system.layer("NiBr2").angle + 1.5
    system = page._dyn_args(preview=True)[0]
    assert system.layer("HOPG").angle == pytest.approx(hopg + 3.5)
    assert s.system.layer("HOPG").angle == pytest.approx(hopg + 2.0)     # not stored until "Keep this angle"
    page._on_dyn_apply(None)
    twist = s.system.layer("NiBr2").angle - s.system.layer("HOPG").angle
    assert twist == pytest.approx(nibr2 - hopg)
    _w(page.link).value = ["HOPG"]                                       # one ticked: no link
    page.angle_widgets["HOPG"].value = s.system.layer("HOPG").angle + 1.0
    assert s.system.layer("NiBr2").angle - s.system.layer("HOPG").angle == pytest.approx(nibr2 - hopg - 1.0)


def test_dynamic_slider_does_not_change_the_system_until_applied(app):
    name = _w(app.explore.dyn_layer).value
    before = app.state.system.layer(name).angle
    _w(app.explore.dyn_angle).value = before + 2.0
    assert app.state.system.layer(name).angle == before
    app.explore._on_dyn_apply(None)
    assert app.state.system.layer(name).angle == pytest.approx(before + 2.0)


def test_presets_and_layer_editors_round_trip(app):
    page = app.system
    _w(page.preset).value = "tase2_hopg"
    page._on_preset(None)
    s = app.state
    assert s.size == pytest.approx(104.4) and [l.name for l in s.system.layers] == ["HOPG", "TaSe2", "CDW"]
    built = page.build()
    np.testing.assert_allclose(built.geometry("CDW"), s.system.geometry("CDW"))
    page.add_editor(Layer.stripe(30.0, angle=10.0, amplitude=0.1, name="stripe"))
    assert [l.name for l in s.system.layers] == ["HOPG", "TaSe2", "CDW", "stripe"]
    page.remove_editor(page.editors[-1])
    assert len(s.system.layers) == 3


def test_three_by_one_stripe_superstructure(app):
    nb = Layer.from_material("NbSe2", angle=10.0)
    system, _ = load_system("snte_nbse2")
    system.layers = [system.layers[0], nb, Layer.superstructure(nb, scale=3 * np.sqrt(3) / 2, rotation=30.0,
                                                                lattice_type="stripe", name="CDW")]
    app.state.set_system(system)
    editor = app.system.editors[-1]
    assert editor.value("kind").startswith("n × 1") and editor.value("n_stripe") == 3
    rebuilt = app.system.build()
    np.testing.assert_allclose(rebuilt.geometry("CDW"), system.geometry("CDW"))


def test_latest_only_drops_intermediate_requests():
    applied = []

    def slow(x):
        time.sleep(0.05)
        return x
    runner = LatestOnly(slow, applied.append)

    async def main():
        for i in range(10):
            runner.submit(i)
            await asyncio.sleep(0.001)
        while runner._running:
            await asyncio.sleep(0.02)
    asyncio.run(main())
    assert applied[-1] == 9 and len(applied) <= 4


def test_changing_the_system_replaces_the_circles_and_the_legend(app):
    s = app.state
    app.explore.static_runner.run_now((s.system.copy(), s.size, s.pixels, False))
    tbg, settings = load_system("twisted_bilayer_graphene")
    s.set_system(tbg, size=settings["size"], pixels=settings["pixels"])
    app.explore.static_runner.run_now((s.system.copy(), s.size, s.pixels, False))
    fig = app.explore.static_maps.fft
    labels = [item.label.value for item in fig.fig.legend[0].items]
    assert {"g1 top", "g1 bottom"} <= set(labels) and not any("NiBr2" in l or "HOPG" in l for l in labels)
    assert set(fig.groups) == set(labels)
    assert len(fig.hover.renderers) == len(labels)
    drawn = [r for r in fig.fig.renderers if any(r is g[1] for g in fig.groups.values())]
    assert drawn[-1] in (fig.groups["g1 top"][1], fig.groups["g1 bottom"][1])     # first order drawn on top


def test_previews_keep_the_fft_range_of_the_full_grid(app):
    from mylattice.gui.pages.explore import render
    s = app.state
    hbn, settings = load_system("graphene_hbn")                         # 40 nm, 512 px: |g1| = 2.95 1/A
    s.set_system(hbn, size=settings["size"], pixels=settings["pixels"])
    kmax = s.effective_kmax()
    assert kmax > 2.95
    r = render(s.system.copy(), s.size, s.pixels, preview=True, kmax=kmax)
    assert np.pi / r["dx"] >= kmax                                       # the preview reaches the atomic peaks
    app.explore.tabs.active = 1
    maps = app.explore.dyn_maps
    app.explore.dyn_runner.run_now(app.explore._dyn_args(preview=True))
    assert maps.fft.fig.x_range.end == pytest.approx(kmax)
    assert {"g1 graphene", "g1 hBN"} <= set(maps.fft.groups)
    assert "too coarse" not in maps.timing.object
    s.set_system(hbn, size=settings["size"], pixels=128)                 # 3.1 A pixels: the atomic peaks fold
    app.explore.dyn_runner.run_now(app.explore._dyn_args(preview=False))
    assert "too coarse for the first-order peaks of graphene" in maps.timing.object


def test_data_tab_with_a_synthetic_scan_and_a_file(app, tmp_path):
    data = app.inference.data
    data._on_example(None)
    assert app.state.image is not None and app.state.image.shape == (app.state.pixels, app.state.pixels)
    assert data.fft.groups                                               # harmonics of the system circled
    rng = np.random.default_rng(0)
    z = rng.normal(size=(32, 32))
    path = tmp_path / "scan.sxm"
    _write_sxm(str(path), [("Z", (z, z[:, ::-1]))], 32, 32, 3.0e-8, "up")
    data.set_scan(open_scan(path.read_bytes(), filename="scan.sxm"))
    assert _w(data.channel).value == "Z forward" and app.state.image.size[1] == pytest.approx(300.0)


def test_region_square_before_and_after_choosing_a_network(app):
    from types import SimpleNamespace
    data, state = app.inference.data, app.state                           # NiBr2 example: 12.75 nm on page 1
    box = data.real.box
    side = lambda: box.right - box.left                                   # noqa: E731
    scan = STMImage(np.random.default_rng(0).normal(size=(512, 512)), 0.685, {"path": "scan"})        # 35.07 nm
    data._levelled, data._fft = scan.data, (np.zeros((8, 8)), np.linspace(-1, 1, 8), np.linspace(-1, 1, 8))
    state.image = scan
    data.update_box()
    assert box.visible and side() == pytest.approx(127.5) and "page 1" in data.region_text.object
    _w(data.cx).value = -10.0                                             # typed
    assert (box.left + box.right) / 2 == pytest.approx(-100.0)
    box.left, box.bottom = 0.0, 20.0                                      # dragged (changes from the browser)
    assert data.center() == pytest.approx((63.8, 83.8), abs=0.06)
    assert data.fit_region()["size"] == pytest.approx(127.5)              # the fit without a network uses it
    _w(data.cx).value = 30.0                                              # outside: back to the edge of the scan
    assert box.right <= 0.5 * 512 * 0.685 + 1e-6 and _w(data.cx).value < 11.2
    state.network = SimpleNamespace(name="net", field_of_view=100.0)
    assert side() == pytest.approx(100.0) and "*net*" in data.region_text.object
    state.network = SimpleNamespace(name="big", field_of_view=400.0)      # more than the scan has
    assert "larger than this scan" in data.region_text.object and data.fit_region() == {}
    state.network = None
    state.set_system(state.system, size=400.0)                            # page 1 not smaller than the scan
    assert not box.visible and "whole scan" in data.region_text.object and data.fit_region() == {}


def test_system_from_the_detected_peaks_and_undo(app):
    data = app.inference.data
    truth, settings = load_system("graphene_hbn")
    app.state.set_system(truth, size=settings["size"], pixels=settings["pixels"])
    data._on_example(None)                                               # synthetic scan of the true system
    start = truth.copy()
    start.layer("graphene").angle, start.layer("hBN").angle = 5.0, -4.0
    start.layer("hBN").a *= 1.02
    app.state.set_system(start, size=settings["size"], pixels=settings["pixels"])
    data._started(data._start(app.state.image, app.state.system.copy(), 12.0))
    s = app.state.system
    assert abs(s.layer("graphene").angle) < 0.1 and abs(s.layer("hBN").a / 2.504 - 1) < 0.005
    assert "first-order peaks" in data.start_report.object and data.undo.visible
    data._on_undo(None)
    assert app.state.system.layer("graphene").angle == pytest.approx(5.0)


def test_network_tab_finds_networks_and_adopts_their_system(app, tmp_path):
    from test_library_layer import _fake_network, nibr2
    _fake_network(tmp_path / "nets", nibr2(), size=100.0, name="nibr2_net")
    tab = app.inference.network
    _w(tab.folders).value = str(tmp_path / "nets")
    tab.scan()
    assert [i.name for i in tab.infos] == ["nibr2_net"]
    assert "fits your scan and system" in tab.overview.object.columns
    adopted = system_of_network(tab.infos[0])
    assert [l.lattice_type for l in adopted.layers] == ["honeycomb", "triangular", "stripe"]
    tab._on_adopt(None)
    assert app.state.size == pytest.approx(100.0)


def test_added_network_folders_are_remembered_and_test_networks_flagged(app, tmp_path, monkeypatch):
    from mylattice.gui import settings
    from test_library_layer import _fake_network, nibr2
    _fake_network(tmp_path / "nets", nibr2(), size=100.0, name="nibr2_net")
    monkeypatch.setenv("MYLATTICE_NETWORKS", str(tmp_path / "nets"))   # also given by the environment
    tab = app.inference.network
    _w(tab.folders).value += "\n" + str(tmp_path / "nets")
    tab.scan()
    assert os.path.normpath(str(tmp_path / "nets")) in settings.load()["network_folders"]
    assert tab.paper_hint.visible                                        # no release folder among them
    info = tab.infos[0]
    info.steps = 2000
    assert info.short_training and "test of the training chain" in info.summary()
    tab.refresh_checks()
    assert tab.overview.object["training steps"][0] == "2 000 (test only)"


def test_residual_uses_a_diverging_map_with_symmetric_limits(app):
    from types import SimpleNamespace
    from mylattice.gui.pages.inference import RESIDUAL_CMAP
    from mylattice.gui.palettes import palette
    rng = np.random.default_rng(1)
    exp = rng.normal(size=(32, 32))
    q = np.zeros((0, 2))
    arrays = {"experiment": exp, "model": exp * 0.9, "residual": exp * 0.1, "kx": np.linspace(-2, 2, 33),
              "ky": np.linspace(-2, 2, 33), "log_power_experiment": np.zeros((33, 33)),
              "log_power_model": np.full((33, 33), -1.0), "log_power_residual": np.full((33, 33), -3.0)}
    arrays["log_power_experiment"][16, 16] = 10.0
    result = SimpleNamespace(arrays=arrays, grid=SimpleNamespace(dx=0.5, n=32),
                             predicted_peaks={"q": q, "order": [], "mask": [], "amplitude": [], "label": []},
                             pspace=SimpleNamespace(system=SimpleNamespace(lattices=[])),
                             experimental_peaks={"q": q}, stage="fit",
                             metrics={"real_space_corr": 0.9, "log_fft_corr": 0.9})
    app.state.result = result
    res = app.inference.results
    _w(res.kind).value = "residual"
    res.redraw()
    view = res.model_real
    assert view.mapper.palette == palette(RESIDUAL_CMAP)
    assert view.mapper.low == pytest.approx(-view.mapper.high)
    assert view.mapper.high == pytest.approx(0.3 * np.ptp(exp))
    fft = res.model_fft                                                   # its FFT, on the grey scale of the scan's
    assert "residual" in fft.fig.title.text and np.all(fft.source.data["image"][0] == -3.0)
    assert (fft.mapper.low, fft.mapper.high) == (res.exp_fft.mapper.low, res.exp_fft.mapper.high)
    _w(res.kind).value = "reconstruction"
    res.redraw()
    assert view.mapper.palette == palette(app.state.cmap_stm)
    assert "reconstruction" in fft.fig.title.text and np.all(fft.source.data["image"][0] == -1.0)


def test_server_starts():
    with socket.socket() as s:
        s.bind(("localhost", 0))
        port = s.getsockname()[1]
    env = dict(os.environ, PYTHONPATH=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
    proc = subprocess.Popen([sys.executable, "-m", "mylattice.gui", "--no-browser", "--port", str(port)], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        for _ in range(120):
            try:
                html = urllib.request.urlopen(f"http://localhost:{port}/mylattice", timeout=5).read().decode()
                break
            except Exception:
                time.sleep(0.5)
        else:
            pytest.fail("the GUI server did not start")
        assert "mylattice" in html
    finally:
        proc.terminate()
        proc.wait(10)
