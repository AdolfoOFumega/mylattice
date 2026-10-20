"""Page 2: manual exploration of the model (static view of a set of angles; dynamic view of one angle)."""
import csv
import io
import time

import numpy as np
import panel as pn

from ...analysis import fourier_power
from ...heterostructure import ANGLE_PERIOD, moire
from ..help import info, tip
from ..state import aliased_layers
from ..views import MapView, system_groups
from ..workers import LatestOnly

PREVIEW_PIXELS = 160          # fewest pixels of a preview (more when the FFT range needs them, up to the full grid)


def preview_pixels(size, pixels, kmax=None):
    """Pixels of a preview: few, but enough for the FFT range kmax (Nyquist pi / dx >= kmax), at most `pixels`."""
    need = int(np.ceil(1.05 * size * kmax / np.pi)) if kmax else 0
    return int(min(int(pixels), max(PREVIEW_PIXELS, need)))


def render(system, size, pixels, preview=False, kmax=None):
    """Simulated image, its Fourier power and the peaks of the model (preview: fast; a lower resolution that still
    covers the FFT range kmax)."""
    t0 = time.perf_counter()
    if preview:
        pixels = preview_pixels(size, pixels, kmax)
        sim = system.simulate(size=size, pixels=pixels, prune_tol=1e-4, single_precision=True)
        logp, kx, ky = fourier_power(sim.image, sim.dx, window=True, pad=1)
    else:
        sim = system.simulate(size=size, pixels=int(pixels))
        logp, kx, ky = fourier_power(sim.image, sim.dx, window=True, pad=2)
    peaks = system.peaks(min_amplitude=1e-3, spectrum=sim.spectrum)
    return {"system": system, "sim": sim, "image": sim.image, "dx": sim.dx, "logp": logp, "kx": kx, "ky": ky,
            "peaks": peaks, "preview": preview, "seconds": time.perf_counter() - t0}


def pair_readout(system, focus=None):
    """Markdown lines with the twist and the longest moire of every pair of untied atomic layers: its period (the
    distance between equivalent stackings) and the row spacing where its FFT peak is."""
    layers = [l for l in system.layers if l.tie is None and l.lattice_type != "stripe"]
    lines = []
    for i, li in enumerate(layers):
        for lj in layers[i + 1:]:
            if focus is not None and focus not in (li.name, lj.name):
                continue
            info_ = moire(system, li.name, lj.name)
            if info_ is None:
                continue
            spacing, constant = info_["period"], info_["lattice_constant"]
            if not np.isfinite(spacing):
                what = "no moiré (identical lattices)"
            elif spacing <= max(system.geometry(li)[0], system.geometry(lj)[0]):
                what = "no long-period moiré (the lattice constants are too different)"
            elif constant is not None:
                what = (f"moiré period {constant / 10:.3f} nm (FFT peak at the row spacing {spacing / 10:.3f} nm, "
                        f"direction {info_['angle']:.1f}°)")
            else:
                what = f"moiré row spacing {spacing / 10:.3f} nm (direction {info_['angle']:.1f}°)"
            lines.append(f"**{lj.name} vs {li.name}**: twist {info_['twist']:+.3f}°, {what}")
    return "  \n".join(lines) or "_no pair of atomic lattices_"


class MapPair:
    """STM image + FFT with circles, updated from a render() result."""

    def __init__(self, state, title_real="simulated STM image", title_fft="Fourier power (FFT)"):
        self.state = state
        self.real = MapView(title_real, "real", state.cmap_stm, width=410, height=410)
        self.fft = MapView(title_fft, "fft", state.cmap_fft, width=410, height=410)
        self.circles = tip(pn.widgets.Checkbox(name="circle the harmonics", value=True, width=170), "circles")
        self.orders = tip(pn.widgets.CheckButtonGroup(name="orders", options=[1, 2, 3, 4, 5, 6, 7],
                                                      value=[1, 2, 3, 4, 5, 6, 7], button_type="light"),
                          "orders_shown")
        self.min_amp = tip(pn.widgets.FloatSlider(name="smallest circled amplitude", start=0.0, end=0.2, step=0.001,
                                                  value=0.01, width=220), "min_amplitude")
        for w in (self.circles, self.orders, self.min_amp):
            _w(w).param.watch(lambda e: self.redraw_circles(), "value")
        self.last = None
        self.timing = pn.pane.Markdown("", styles={"color": "#777", "font-size": "0.8em"})
        self.panes = pn.Row(pn.pane.Bokeh(self.real.fig), pn.pane.Bokeh(self.fft.fig))
        self.controls = pn.Column(pn.Row(self.circles, self.orders, self.min_amp), self.timing)

    def apply(self, r):
        self.last = r
        s = self.state
        self.real.set_cmap(s.cmap_stm)
        self.fft.set_cmap(s.cmap_fft)
        self.real.set_real(r["image"], r["dx"])
        kmax = s.effective_kmax()                       # the range of the full grid, also for previews (no jumps)
        self.fft.set_fft(r["logp"], r["kx"], r["ky"], kmax, s.fft_contrast)
        self.redraw_circles()
        text = f"{r['image'].shape[0]} px, {1e3 * r['seconds']:.0f} ms" + (" (preview)" if r["preview"] else "")
        dx = s.size / s.pixels
        folded = aliased_layers(r["system"], dx)
        if folded:
            names = ", ".join(f"{n} (|g| = {q:.2f} 1/Å)" for n, q in folded)
            text += (f"  \n⚠ The pixel ({dx:.2f} Å) is too coarse for the first-order peaks of {names}: they lie "
                     f"beyond the Nyquist wavevector {np.pi / dx:.2f} 1/Å and fold back into the FFT. Use more "
                     f"pixels or a smaller scan (page 1 · System, Scan).")
        self.timing.object = text

    def redraw_circles(self):
        r = self.last
        if r is None:
            return
        kmax = self.state.effective_kmax()
        groups = system_groups(r["system"], r["peaks"], kmax, min_amplitude=float(_w(self.min_amp).value))
        self.fft.set_circles(groups)
        hidden = set(range(1, 8)) - set(_w(self.orders).value)
        self.fft.show_circles(bool(_w(self.circles).value), hidden)


def _w(x):
    return x[0] if isinstance(x, pn.Row) else x


class ExplorePage:
    def __init__(self, state):
        self.state = state
        self._busy = False
        # ............................................................ model parameters
        s = state.system
        self.beta = tip(pn.widgets.EditableFloatSlider(name="β (nonlinearity)", start=0.0, end=10.0, step=0.01,
                                                       value=s.beta, width=260), "beta")
        self.gamma = tip(pn.widgets.EditableFloatSlider(name="γ (coupling)", start=0.0, end=20.0, step=0.01,
                                                        value=s.gamma, width=260), "gamma")
        self.z = tip(pn.widgets.EditableFloatSlider(name="z (vacuum decay, Å)", start=0.0, end=8.0, step=0.01,
                                                    value=s.z, width=260), "z")
        self.suggest = tip(pn.widgets.Button(name="Suggested starting values", button_type="light", width=220),
                           "suggest")
        self.suggest.on_click(self._on_suggest)
        self.amplitudes = pn.Column()
        self.amp_widgets = {}
        for w in (self.beta, self.gamma, self.z):
            _w(w).param.watch(self._on_param, "value")
            _w(w).param.watch(self._on_param_final, "value_throttled")
        self.angles = pn.Column()
        self.angle_widgets = {}
        self.link = tip(pn.widgets.CheckBoxGroup(name="Rotate together", options=[], value=[], inline=True),
                        "link_angles")
        _w(self.link).param.watch(lambda e: self._on_link(), "value")
        params_box = pn.Column(
            pn.Card(self.beta, self.gamma, self.z, pn.pane.Markdown("**Amplitudes**"), self.amplitudes, self.suggest,
                    title="Model parameters", width=320, collapsible=False),
            pn.Card(self.angles, pn.pane.Markdown("**Rotate together** (their relative angles stay fixed)"),
                    self.link, title="Angles of the layers (°)", width=320, collapsible=False))
        # ............................................................ static
        self.static_maps = MapPair(state)
        self.readout = pn.pane.Markdown("", sizing_mode="stretch_width")
        self.table = pn.pane.DataFrame(_empty_table(), index=False, sizing_mode="stretch_width",
                                       styles={"max-height": "280px", "overflow-y": "auto", "font-size": "0.85em"})
        self.exports = self._export_row()
        static = pn.Column(
            self.static_maps.panes, self.static_maps.controls,
            self.readout, tip(pn.pane.Markdown("**Fourier peaks of the model** (strongest first)"),
                              "harmonics_table"), self.table,
            self.exports, sizing_mode="stretch_width")
        # ............................................................ dynamic
        self.dyn_maps = MapPair(state, "simulated STM image (live)", "Fourier power (live)")
        self.dyn_layer = tip(pn.widgets.Select(name="Layer to rotate", options=[], width=170), "dyn_layer")
        self.dyn_range = tip(pn.widgets.FloatInput(name="± range (°)", value=5.0, step=0.5, start=0.1, end=180.0,
                                                   width=110), "dyn_range")
        self.dyn_angle = tip(pn.widgets.FloatSlider(name="angle (°)", start=-5, end=5, step=0.01, value=0.0,
                                                    width=420), "dyn_angle")
        self.dyn_player = tip(pn.widgets.Player(name="sweep", start=0, end=200, value=0, step=1, interval=120,
                                                loop_policy="reflect", width=420, show_value=False), "dyn_player")
        self.dyn_apply = tip(pn.widgets.Button(name="Keep this angle", button_type="primary", width=150),
                             "dyn_apply")
        self.dyn_readout = pn.pane.Markdown("", sizing_mode="stretch_width")
        _w(self.dyn_layer).param.watch(self._on_dyn_layer, "value")
        _w(self.dyn_range).param.watch(self._on_dyn_layer, "value")
        _w(self.dyn_angle).param.watch(self._on_dyn_angle, "value")
        _w(self.dyn_angle).param.watch(self._on_dyn_final, "value_throttled")
        _w(self.dyn_player).param.watch(self._on_player, "value")
        self.dyn_apply.on_click(self._on_dyn_apply)
        dynamic = pn.Column(
            pn.Row(self.dyn_layer, self.dyn_range, pn.Column(pn.Spacer(height=18), self.dyn_apply)),
            pn.Row(self.dyn_angle), pn.Row(self.dyn_player), self.dyn_readout,
            self.dyn_maps.panes, self.dyn_maps.controls, sizing_mode="stretch_width")
        self.tabs = pn.Tabs(("Static", static), ("Dynamic (one angle)", dynamic), dynamic=False)
        self.tabs.param.watch(lambda e: self.refresh(), "active")
        self.view = pn.Column(info("explore"), pn.Row(params_box, self.tabs), sizing_mode="stretch_width")
        # ............................................................ workers
        self.static_runner = LatestOnly(lambda args: render(*args), self._apply_static, self._error)
        self.dyn_runner = LatestOnly(lambda args: render(*args), self._apply_dynamic, self._error)
        self.error = pn.pane.Alert("", alert_type="danger", visible=False)
        self.view.insert(1, self.error)
        state.param.watch(lambda e: self.on_system(), "version")
        state.param.watch(lambda e: self.refresh(), "display")
        self.on_system()

    # .................................................................................... system changes
    def on_system(self):
        """Rebuild the per-layer widgets when the layers change, update values, re-render the visible view."""
        if getattr(self, "_own_change", False):
            return
        s = self.state.system
        self._busy = True
        try:
            for w, v in ((self.beta, s.beta), (self.gamma, s.gamma), (self.z, s.z)):
                if abs(_w(w).value - v) > 1e-12:
                    _w(w).value = float(v)
            names = [l.name for l in s.layers]
            if list(self.amp_widgets) != names:
                self.amp_widgets = {}
                for layer in s.layers:
                    w = pn.widgets.EditableFloatSlider(name=f"A {layer.name}", start=0.0, end=2.0, step=0.001,
                                                       value=float(layer.amplitude), width=260)
                    w.param.watch(lambda e, n=layer.name: self._on_amplitude(n, e, final=False), "value")
                    w.param.watch(lambda e, n=layer.name: self._on_amplitude(n, e, final=True), "value_throttled")
                    self.amp_widgets[layer.name] = w
                self.amplitudes.objects = [tip(w, "amplitude_slider") for w in self.amp_widgets.values()]
            else:
                for layer in s.layers:
                    w = self.amp_widgets[layer.name]
                    if abs(w.value - layer.amplitude) > 1e-12:
                        w.value = float(layer.amplitude)
            untied = [l.name for l in s.layers if l.tie is None]
            if list(self.angle_widgets) != untied:
                self.angle_widgets = {}
                for name in untied:
                    layer = s.layer(name)
                    w = pn.widgets.FloatInput(name=name, value=float(layer.angle), step=0.1, width=260)
                    w.param.watch(lambda e, n=name: self._on_static_angle(n, e), "value")
                    self.angle_widgets[name] = w
                self.angles.objects = [tip(w, "static_angle") for w in self.angle_widgets.values()]
            else:
                for name, w in self.angle_widgets.items():
                    angle = s.layer(name).angle
                    if abs(w.value - angle) > 1e-9:
                        w.value = float(angle)
            link = _w(self.link)
            if list(link.options) != untied:
                kept = [n for n in link.value if n in untied]
                link.options = untied
                link.value = kept
            dyn = _w(self.dyn_layer)
            reset = list(dyn.options) != untied
            if reset:
                dyn.options = untied
                atomic = [n for n in untied if s.layer(n).lattice_type != "stripe"]
                dyn.value = (atomic or untied or [None])[0]
        finally:
            self._busy = False
        name = _w(self.dyn_layer).value
        if reset or name is None or abs(self.state.system.layer(name).angle - getattr(self, "_dyn_center", 1e9)) > 1e-9:
            self._reset_dyn_slider()
        self.refresh()

    def refresh(self, preview=False):
        s = self.state
        args = (s.system.copy(), s.size, s.pixels, preview, s.effective_kmax())
        if self.tabs.active == 0:
            self.static_runner.submit(args)
        else:
            self.dyn_runner.submit(self._dyn_args(preview))

    def _error(self, err):
        self.error.object = f"could not simulate: {err}"
        self.error.visible = True

    # .................................................................................... parameter widgets
    def _on_param(self, event):
        if self._busy:
            return
        s = self.state.system
        s.beta, s.gamma, s.z = float(_w(self.beta).value), float(_w(self.gamma).value), float(_w(self.z).value)
        self._notify(preview=True)

    def _on_param_final(self, event):
        if self._busy:
            return
        self._notify(preview=False)

    def _on_amplitude(self, name, event, final):
        if self._busy:
            return
        self.state.system.layer(name).amplitude = float(event.new)
        self._notify(preview=not final)

    def linked(self, name):
        """The other layers that rotate together with `name` (Rotate together, two or more ticked)."""
        chosen = list(_w(self.link).value)
        return [n for n in chosen if n != name] if name in chosen and len(chosen) >= 2 else []

    def _rotate(self, system, name, angle):
        """Set the angle of a layer of `system` and turn the layers linked to it by the same amount."""
        delta = float(angle) - system.layer(name).angle
        system.layer(name).angle = float(angle)
        for other in self.linked(name):
            system.layer(other).angle += delta
        return delta

    def _on_link(self):
        if self._busy:
            return
        if self.tabs.active == 1:                                # the live view with the new link
            self.dyn_runner.submit(self._dyn_args(preview=False))

    def _on_static_angle(self, name, event):
        if self._busy:
            return
        self._rotate(self.state.system, name, event.new)
        others = self.linked(name)
        if others:
            self._busy = True
            try:
                for other in others:
                    self.angle_widgets[other].value = float(self.state.system.layer(other).angle)
            finally:
                self._busy = False
        self._notify(preview=False)

    def _notify(self, preview):
        """The system was changed in place by this page: tell the other pages, re-render here."""
        self._own_change = True
        try:
            self.state.changed()
        finally:
            self._own_change = False
        self.refresh(preview=preview)

    def _on_suggest(self, event):
        s = self.state.system
        s.beta, s.gamma, s.z = 1.0, 1.0, 2.0
        for k, layer in enumerate(s.layers):
            layer.amplitude = 1.0 if k == 0 else 0.5
        self.state.changed()

    # .................................................................................... static view
    def _apply_static(self, r):
        self.error.visible = False
        self.static_maps.apply(r)
        self.readout.object = pair_readout(r["system"])
        if not r["preview"]:
            self.table.object = _harmonics_frame(r["sim"])

    def _export_row(self):
        png = tip(pn.widgets.FileDownload(callback=lambda: self._figure("png"), filename="simulation.png",
                                          label="Figure (PNG)", button_type="light", width=140), "export_png")
        svg = tip(pn.widgets.FileDownload(callback=lambda: self._figure("svg"), filename="simulation.svg",
                                          label="Figure (SVG)", button_type="light", width=140), "export_svg")
        npz = tip(pn.widgets.FileDownload(callback=self._npz, filename="simulation.npz", label="Data (npz)",
                                          button_type="light", width=130), "export_npz")
        csv_ = tip(pn.widgets.FileDownload(callback=self._csv, filename="harmonics.csv", label="Harmonics (CSV)",
                                           button_type="light", width=150), "export_csv")
        py = tip(pn.widgets.FileDownload(callback=self._py, filename="simulation.py", label="Python script",
                                         button_type="light", width=140), "export_py")
        return pn.Row(png, svg, npz, csv_, py)

    def _sim(self):
        r = self.static_maps.last
        if r is None or r["preview"]:
            r = render(self.state.system.copy(), self.state.size, self.state.pixels)
        return r

    def _figure(self, fmt):
        from ...plotting import plot_simulation
        r = self._sim()
        fig = plot_simulation(r["sim"], kmax=self.state.effective_kmax(r["dx"]), cmap=self.state.cmap_stm,
                              fft_cmap=self.state.cmap_fft, pyplot=False)
        buf = io.BytesIO()
        fig.savefig(buf, format=fmt, dpi=200, bbox_inches="tight")
        buf.seek(0)
        return buf

    def _npz(self):
        r = self._sim()
        buf = io.BytesIO()
        np.savez_compressed(buf, image=r["image"], dx=r["dx"], log_power=r["logp"], kx=r["kx"], ky=r["ky"],
                            peak_q=r["peaks"]["q"], peak_order=r["peaks"]["order"],
                            peak_amplitude=r["peaks"]["amplitude"])
        buf.seek(0)
        return buf

    def _csv(self):
        table = self._sim()["sim"].harmonics(min_amplitude=1e-3)
        text = io.StringIO()
        w = csv.writer(text)
        system = self._sim()["system"]
        w.writerow(["kx_1/A", "ky_1/A", "q_1/A", "row_spacing_A", "lattice_constant_A", "angle_deg", "order", "kind",
                    "layers", "label", "relative_amplitude"])
        for r in table:
            a = _lattice_constant(system, r)
            w.writerow([f"{r['kx']:.6f}", f"{r['ky']:.6f}", f"{r['q']:.6f}", f"{r['period']:.4f}",
                        "" if a is None else f"{a:.4f}", f"{r['angle']:.3f}", r["order"], r["kind"],
                        "+".join(r["layers"]), r["label"], f"{r['amplitude']:.6g}"])
        return io.BytesIO(text.getvalue().encode("utf-8"))

    def _py(self):
        return io.BytesIO(self.state.system.to_python(size=self.state.size, pixels=self.state.pixels).encode())

    # .................................................................................... dynamic view
    def _reset_dyn_slider(self):
        name = _w(self.dyn_layer).value
        if not name:
            return
        center = float(self.state.system.layer(name).angle)
        half = float(_w(self.dyn_range).value)
        slider = _w(self.dyn_angle)
        self._busy = True
        try:
            slider.start, slider.end = center - half, center + half
            slider.value = center
            player = _w(self.dyn_player)
            player.value = 100
        finally:
            self._busy = False
        self._dyn_center, self._dyn_half = center, half

    def _on_dyn_layer(self, event):
        if self._busy:
            return
        self._reset_dyn_slider()
        self.refresh()

    def _dyn_args(self, preview):
        system = self.state.system.copy()
        name = _w(self.dyn_layer).value
        if name:
            self._rotate(system, name, _w(self.dyn_angle).value)
        return (system, self.state.size, self.state.pixels, preview, self.state.effective_kmax())

    def _on_dyn_angle(self, event):
        if self._busy:
            return
        self.dyn_runner.submit(self._dyn_args(preview=True))

    def _on_dyn_final(self, event):
        if self._busy:
            return
        self.dyn_runner.submit(self._dyn_args(preview=False))

    def _on_player(self, event):
        if self._busy:
            return
        half = getattr(self, "_dyn_half", 5.0)
        center = getattr(self, "_dyn_center", 0.0)
        value = center - half + 2 * half * event.new / 200.0
        slider = _w(self.dyn_angle)
        self._busy = True
        try:
            slider.value = round(value, 4)
        finally:
            self._busy = False
        self.dyn_runner.submit(self._dyn_args(preview=True))

    def _on_dyn_apply(self, event):
        name = _w(self.dyn_layer).value
        if not name:
            return
        self._rotate(self.state.system, name, _w(self.dyn_angle).value)
        self._dyn_center = float(_w(self.dyn_angle).value)
        self.state.changed()

    def _apply_dynamic(self, r):
        self.error.visible = False
        self.dyn_maps.apply(r)
        name = _w(self.dyn_layer).value
        self.dyn_readout.object = pair_readout(r["system"], focus=name)


ROW_SPACING = "row spacing d (Å)"
LATTICE_CONSTANT = "lattice constant a (Å)"


def _lattice_constant(system, row):
    """Lattice constant behind a first-order peak of one layer (2 d / sqrt(3) for hexagonal lattices), else None."""
    from ...heterostructure import lattice_constant_of_peak
    layers = row["layers"]
    if not isinstance(layers, (tuple, list)):                # assign_peaks joins the layers with "+"
        layers = tuple(filter(None, str(layers).split("+")))
    if row.get("order") != 1 or len(layers) != 1:
        return None
    try:
        return lattice_constant_of_peak(system.layer(layers[0]).lattice_type, row["period"])
    except KeyError:
        return None


def _empty_table():
    import pandas as pd
    return pd.DataFrame({"order": [], "kind": [], "origin": [], ROW_SPACING: [], LATTICE_CONSTANT: [],
                         "|q| (1/Å)": [], "angle (°)": [], "amplitude": []})


def _harmonics_frame(sim, n=300):
    import pandas as pd
    rows = sim.harmonics(min_amplitude=1e-3).rows[:n]
    consts = [_lattice_constant(sim.system, r) for r in rows]
    return pd.DataFrame({"order": [r["order"] for r in rows], "kind": [r["kind"] for r in rows],
                         "origin": [r["label"] for r in rows],
                         ROW_SPACING: [round(r["period"], 3) for r in rows],
                         LATTICE_CONSTANT: ["" if a is None else round(a, 3) for a in consts],
                         "|q| (1/Å)": [round(r["q"], 4) for r in rows],
                         "angle (°)": [round(r["angle"], 2) for r in rows],
                         "amplitude": [round(r["amplitude"], 5) for r in rows]})
