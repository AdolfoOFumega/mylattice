"""Page 1: definition of the multilattice system (layers from the database or custom, superstructures, scan)."""
import io
import json
import math

import numpy as np
import panel as pn

from ...examples import EXAMPLES, load_system
from ...heterostructure import ANGLE_PERIOD, Heterostructure, Layer
from ...materials import MATERIALS, SUPERSTRUCTURES
from ..help import info, tip
from ..palettes import FFT_COLORMAPS, STM_COLORMAPS

SOURCES = {"database material": "material", "custom lattice": "custom", "stripe": "stripe",
           "superstructure (CDW) of another layer": "superstructure"}
CUSTOM_TYPES = ["triangular", "honeycomb", "square", "rectangular"]
KINDS = {"2x2": "2x2", "3x3": "3x3", "4x4": "4x4", "√3 × √3 R30°": "sqrt3", "√7 × √7": "sqrt7",
         "√13 × √13 (star of David)": "sqrt13", "n × 1 stripe (unidirectional CDW)": "stripe_n",
         "custom scale and rotation": "custom"}
STRIPE_DIRECTIONS = {"along b1 (+30°)": 30.0, "along b2 (+90°)": 90.0, "along b1 + b2 (−30°)": -30.0}


def _material_options():
    return sorted(MATERIALS, key=str.lower)


class LayerEditor:
    """Widgets of one layer; to_layer() builds the mylattice Layer."""

    def __init__(self, page, layer=None):
        self.page = page
        self.name = tip(pn.widgets.TextInput(name="Name", value="layer", width=150), "layer_name")
        self.source = tip(pn.widgets.Select(name="Kind of layer", options=list(SOURCES), width=230), "layer_source")
        self.material = tip(pn.widgets.Select(name="Material", options=_material_options(), value="graphite",
                                              width=160), "layer_material")
        self.lattice_type = tip(pn.widgets.Select(name="Lattice type", options=CUSTOM_TYPES, width=130), "layer_type")
        self.a = tip(pn.widgets.FloatInput(name="a (Å)", value=2.461, step=0.001, start=0.1, width=110), "layer_a")
        self.b = tip(pn.widgets.FloatInput(name="b (Å)", value=2.461, step=0.001, start=0.1, width=110), "layer_b")
        self.angle = tip(pn.widgets.FloatInput(name="Angle (°)", value=0.0, step=0.1, width=110), "layer_angle")
        self.amplitude = tip(pn.widgets.FloatInput(name="Amplitude A", value=1.0, step=0.01, start=0.0, width=110),
                             "layer_amplitude")
        self.parent = tip(pn.widgets.Select(name="Superstructure of", options=[], width=140), "layer_parent")
        self.kind = tip(pn.widgets.Select(name="Superstructure", options=list(KINDS), width=230), "layer_kind")
        self.n_stripe = tip(pn.widgets.IntInput(name="n (stripe period in rows)", value=3, start=2, end=12, width=150),
                            "layer_kind")
        self.direction = tip(pn.widgets.Select(name="Stripe direction", options=list(STRIPE_DIRECTIONS), width=170),
                             "layer_kind")
        self.mirror = tip(pn.widgets.Checkbox(name="mirror (opposite chirality)", value=False), "layer_mirror")
        self.scale = tip(pn.widgets.FloatInput(name="scale (a / a parent)", value=2.0, step=0.01, start=0.01,
                                               width=140), "layer_scale")
        self.rotation = tip(pn.widgets.FloatInput(name="rotation (°)", value=0.0, step=0.1, width=110),
                            "layer_rotation")
        self.note = pn.pane.Markdown("", styles={"color": "#555", "font-size": "0.85em"}, margin=(0, 10))
        self.remove = tip(pn.widgets.Button(name="Remove", button_type="light", width=90), "remove_layer")
        self.duplicate = tip(pn.widgets.Button(name="Duplicate", button_type="light", width=90), "duplicate_layer")
        self.remove.on_click(lambda e: self.page.remove_editor(self))
        self.duplicate.on_click(lambda e: self.page.duplicate_editor(self))
        self._busy = False
        if layer is not None:
            self.set_layer(layer, page.state.system)
        self.card = pn.Card(self._layout(), title=self.name.value, sizing_mode="stretch_width", collapsible=True,
                            header_background="#f4f7fb")
        for name in ("name", "source", "material", "lattice_type", "a", "b", "angle", "amplitude", "parent", "kind",
                     "n_stripe", "direction", "mirror", "scale", "rotation"):
            self.widget(name).param.watch(self._changed, "value")
        self._update_visibility()

    # widgets wrapped by tip() may be a Row(widget, icon): the widget itself is its first element
    @staticmethod
    def _w(x):
        return x[0] if isinstance(x, pn.Row) else x

    def widget(self, name):
        return self._w(getattr(self, name))

    def value(self, name):
        return self.widget(name).value

    def set(self, name, value):
        self.widget(name).value = value

    def _layout(self):
        return pn.Column(
            pn.Row(self.name, self.source, self.remove, self.duplicate),
            pn.Row(self.material, self.lattice_type, self.a, self.b),
            pn.Row(self.parent, self.kind, self.n_stripe, self.direction, self.scale, self.rotation, self.mirror),
            pn.Row(self.angle, self.amplitude, self.note), sizing_mode="stretch_width")

    def _update_visibility(self):
        source = SOURCES[self.value("source")]
        kind = KINDS[self.value("kind")]
        show = {
            "material": source == "material",
            "lattice_type": source == "custom",
            "a": source in ("material", "custom", "stripe"),
            "b": (source == "custom" and self.value("lattice_type") == "rectangular")
                 or (source == "material" and MATERIALS[self.value("material")]["lattice_type"] == "rectangular"),
            "angle": source != "superstructure",
            "parent": source == "superstructure",
            "kind": source == "superstructure",
            "n_stripe": source == "superstructure" and kind == "stripe_n",
            "direction": source == "superstructure" and kind == "stripe_n",
            "mirror": source == "superstructure" and kind in ("sqrt7", "sqrt13"),
            "scale": source == "superstructure" and kind == "custom",
            "rotation": source == "superstructure" and kind == "custom",
        }
        for name, visible in show.items():
            getattr(self, name).visible = visible
        self.a_label()

    def a_label(self):
        source = SOURCES[self.value("source")]
        self.widget("a").name = "period (Å)" if source == "stripe" else "a (Å)"

    def _changed(self, event):
        if self._busy:
            return
        if event.obj is self.widget("material"):
            entry = MATERIALS[event.new]
            self._busy = True
            self.set("a", float(entry["a"]))
            if entry.get("b"):
                self.set("b", float(entry["b"]))
            self._busy = False
            if self.value("name") in ("layer",) or self.value("name") == event.old:
                self._busy = True
                self.set("name", event.new)
                self._busy = False
        if event.obj is self.widget("name"):
            self.card.title = event.new
        self._update_visibility()
        self.page.changed()

    # .................................................................................... conversion
    def set_layer(self, layer, system=None):
        self._busy = True
        try:
            self.set("name", layer.name)
            self.set("amplitude", float(layer.amplitude))
            if layer.tie is not None:
                self.set("source", "superstructure (CDW) of another layer")
                self.page_parent_options(default=layer.tie["to"])
                kind, extra = _kind_of(layer)
                self.set("kind", next(k for k, v in KINDS.items() if v == kind))
                if kind == "stripe_n":
                    self.set("n_stripe", extra["n"])
                    self.set("direction", extra["direction"])
                elif kind in ("sqrt7", "sqrt13"):
                    self.set("mirror", extra.get("mirror", False))
                elif kind == "custom":
                    self.set("scale", float(layer.tie["scale"]))
                    self.set("rotation", float(layer.tie["rotation"]))
            elif layer.lattice_type == "stripe":
                self.set("source", "stripe")
                self.set("a", float(layer.a))
                self.set("angle", float(layer.angle))
            elif layer.material and layer.material in MATERIALS \
                    and MATERIALS[layer.material]["lattice_type"] == layer.lattice_type:
                self.set("source", "database material")
                self.set("material", layer.material)
                self.set("a", float(layer.a))
                if layer.b is not None:
                    self.set("b", float(layer.b))
                self.set("angle", float(layer.angle))
            else:
                self.set("source", "custom lattice")
                self.set("lattice_type", layer.lattice_type)
                self.set("a", float(layer.a))
                if layer.b is not None:
                    self.set("b", float(layer.b))
                self.set("angle", float(layer.angle))
        finally:
            self._busy = False
        if hasattr(self, "card"):
            self.card.title = layer.name
            self._update_visibility()

    def page_parent_options(self, default=None):
        names = [e.value("name") for e in self.page.editors if e is not self and
                 SOURCES[e.value("source")] != "superstructure"]
        if default is not None and default not in names:
            names.append(default)
        w = self.widget("parent")
        current = w.value
        w.options = names
        if default is not None:
            w.value = default
        elif current in names:
            w.value = current
        elif names:
            w.value = names[0]

    def to_layer(self):
        name = self.value("name").strip()
        source = SOURCES[self.value("source")]
        A = float(self.value("amplitude") or 0.0)
        if source == "material":
            material = self.value("material")
            entry = MATERIALS[material]
            b = float(self.value("b")) if entry["lattice_type"] == "rectangular" else None
            return Layer(name, entry["lattice_type"], a=float(self.value("a")), b=b, angle=float(self.value("angle")),
                         amplitude=A, material=material)
        if source == "custom":
            t = self.value("lattice_type")
            b = float(self.value("b")) if t == "rectangular" else None
            return Layer(name, t, a=float(self.value("a")), b=b, angle=float(self.value("angle")), amplitude=A)
        if source == "stripe":
            return Layer.stripe(float(self.value("a")), angle=float(self.value("angle")), amplitude=A, name=name)
        parent = self.value("parent")
        if not parent:
            raise ValueError(f"layer {name!r}: choose the parent layer of the superstructure")
        kind = KINDS[self.value("kind")]
        if kind == "stripe_n":
            n = int(self.value("n_stripe"))
            return Layer.superstructure(parent, scale=n * math.sqrt(3) / 2, rotation=STRIPE_DIRECTIONS[
                self.value("direction")], amplitude=A, name=name, lattice_type="stripe")
        if kind == "custom":
            return Layer.superstructure(parent, scale=float(self.value("scale")),
                                        rotation=float(self.value("rotation")), amplitude=A, name=name)
        return Layer.superstructure(parent, kind=kind, amplitude=A, name=name, mirror=bool(self.value("mirror")))


def _kind_of(layer):
    """(kind key, extra) of a superstructure layer, for the editor."""
    s, r = layer.tie["scale"], layer.tie["rotation"]
    if layer.lattice_type == "stripe":
        n = s / (math.sqrt(3) / 2)
        if abs(n - round(n)) < 1e-3:
            for label, rot in STRIPE_DIRECTIONS.items():
                if abs(((r - rot) + 90) % 180 - 90) < 1e-3:
                    return "stripe_n", {"n": int(round(n)), "direction": label}
        return "custom", {}
    for kind, entry in SUPERSTRUCTURES.items():
        if abs(s - entry["scale"]) < 1e-6:
            if abs(r - entry["angle"]) < 1e-6:
                return kind, {"mirror": False}
            if abs(r + entry["angle"]) < 1e-6:
                return kind, {"mirror": True}
    return "custom", {}


class SystemPage:
    """The layers, the scan (size, pixels, order) and the display settings."""

    def __init__(self, state):
        self.state = state
        self.editors = []
        self._busy = False
        self.preset = tip(pn.widgets.Select(name="Start from an example",
                                            options={v[0]: k for k, v in EXAMPLES.items()}, value="nibr2_hopg",
                                            width=260), "preset")
        self.load_preset = pn.widgets.Button(name="Load example", button_type="primary", width=130)
        self.load_preset.description = "Replace the current system by the chosen example."
        self.load_preset._mylattice_help = "preset"
        self.load_preset.on_click(self._on_preset)
        self.upload = tip(pn.widgets.FileInput(accept=".yaml,.yml,.json", multiple=False, width=260), "load_system")
        self.upload.param.watch(self._on_upload, "value")
        self.download = tip(pn.widgets.FileDownload(callback=self._yaml, filename="system.yaml",
                                                    label="Save system (YAML)", button_type="success", width=200),
                            "save_system")
        self.add = tip(pn.widgets.Button(name="+ Add a layer", button_type="primary", width=160), "add_layer")
        self.add.on_click(lambda e: self.add_editor(Layer.from_material("graphite", name=self._new_name("graphite"))))
        self.size = tip(pn.widgets.FloatInput(name="Scan size (nm)", value=state.size / 10, step=0.5, start=0.5,
                                              width=140), "scan_size")
        self.pixels = tip(pn.widgets.Select(name="Pixels", options=[128, 192, 256, 384, 512, 768, 1024],
                                            value=state.pixels if state.pixels in (128, 192, 256, 384, 512, 768, 1024)
                                            else 256, width=100), "pixels")
        self.order = tip(pn.widgets.IntInput(name="Order N", value=state.system.order, start=1, end=7, width=100),
                         "order")
        self.work_function = tip(pn.widgets.FloatInput(name="Work function (eV)", value=state.system.work_function,
                                                       step=0.1, start=1.0, end=10.0, width=150), "work_function")
        self.cmap_stm = tip(pn.widgets.Select(name="STM colormap", options=STM_COLORMAPS, value=state.cmap_stm,
                                              width=140), "cmap_stm")
        self.cmap_fft = tip(pn.widgets.Select(name="FFT colormap", options=FFT_COLORMAPS, value=state.cmap_fft,
                                              width=140), "cmap_fft")
        self.kmax_auto = tip(pn.widgets.Checkbox(name="automatic FFT range", value=True), "kmax_auto")
        self.kmax = tip(pn.widgets.FloatInput(name="FFT range kmax (1/Å)", value=3.0, step=0.1, start=0.05, width=170),
                        "kmax")
        self.contrast = tip(pn.widgets.RangeSlider(name="FFT contrast (percentiles)", start=0, end=100,
                                                   value=state.fft_contrast, step=0.05, width=260), "fft_contrast")
        for w in (self.size, self.pixels, self.order, self.work_function):
            self._w(w).param.watch(self._on_scan, "value")
        for w in (self.cmap_stm, self.cmap_fft, self.kmax_auto, self.kmax, self.contrast):
            self._w(w).param.watch(self._on_display, "value")
        self.error = pn.pane.Alert("", alert_type="danger", visible=False, sizing_mode="stretch_width")
        self.summary = pn.pane.Markdown("", sizing_mode="stretch_width", styles={"font-family": "monospace",
                                                                                "font-size": "0.85em"})
        self.layers_box = pn.Column(sizing_mode="stretch_width")
        state.param.watch(self._on_external_system, "system")
        state.param.watch(self._on_version, "version")
        self.set_editors(state.system)
        self.view = pn.Column(
            info("system", collapsed=False),
            pn.Row(self.preset, pn.Column(pn.Spacer(height=18), self.load_preset), self.upload,
                   pn.Column(pn.Spacer(height=18), self.download)),
            pn.pane.Markdown("### Layers"),
            self.layers_box, self.add, self.error,
            pn.pane.Markdown("### Scan and model"),
            pn.Row(self.size, self.pixels, self.order, self.work_function),
            pn.pane.Markdown("### Display"),
            pn.Row(self.cmap_stm, self.cmap_fft, self.kmax_auto, self.kmax, self.contrast),
            pn.pane.Markdown("### Summary"), self.summary, sizing_mode="stretch_width")
        self._update_summary()

    @staticmethod
    def _w(x):
        return x[0] if isinstance(x, pn.Row) else x

    # .................................................................................... editors
    def _new_name(self, base):
        names = {e.value("name") for e in self.editors}
        if base not in names:
            return base
        k = 2
        while f"{base}{k}" in names:
            k += 1
        return f"{base}{k}"

    def set_editors(self, system):
        was_busy, self._busy = self._busy, True
        try:
            self.editors = []
            for layer in system.layers:
                self.editors.append(LayerEditor(self, layer))
            for e in self.editors:
                if SOURCES[e.value("source")] == "superstructure":
                    parent = next(l.tie["to"] for l in system.layers if l.name == e.value("name"))
                    e.page_parent_options(default=parent)
            self.layers_box.objects = [e.card for e in self.editors]
        finally:
            self._busy = was_busy

    def add_editor(self, layer):
        editor = LayerEditor(self, layer)
        self.editors.append(editor)
        self.layers_box.append(editor.card)
        self.changed()

    def remove_editor(self, editor):
        if len(self.editors) <= 1:
            self._show_error("a system needs at least one layer")
            return
        self.editors.remove(editor)
        self.layers_box.objects = [e.card for e in self.editors]
        self.changed()

    def duplicate_editor(self, editor):
        try:
            layer = editor.to_layer()
        except ValueError as err:
            self._show_error(str(err))
            return
        layer.name = self._new_name(layer.name)
        if layer.tie is None:
            layer.angle += 1.0
        self.add_editor(layer)

    def _show_error(self, text):
        self.error.object = text
        self.error.visible = bool(text)

    # .................................................................................... changes
    def build(self):
        """Heterostructure of the editors and the scan settings (ValueError if inconsistent)."""
        for e in self.editors:
            if SOURCES[e.value("source")] == "superstructure":
                e.page_parent_options()
        layers = [e.to_layer() for e in self.editors]
        old = self.state.system
        return Heterostructure(layers, order=int(self._w(self.order).value), beta=old.beta, gamma=old.gamma, z=old.z,
                               work_function=float(self._w(self.work_function).value), name=old.name)

    def changed(self):
        if self._busy:
            return
        try:
            system = self.build()
        except (ValueError, KeyError) as err:
            self._show_error(str(err.args[0] if err.args else err))
            return
        self._show_error("")
        self._busy = True
        try:
            self.state.set_system(system)
        finally:
            self._busy = False
        self._update_summary()

    def _on_scan(self, event):
        if self._busy:
            return
        self.state.size = float(self._w(self.size).value) * 10.0
        self.state.pixels = int(self._w(self.pixels).value)
        self.changed()

    def _on_display(self, event):
        s = self.state
        s.cmap_stm = self._w(self.cmap_stm).value
        s.cmap_fft = self._w(self.cmap_fft).value
        s.kmax_auto = bool(self._w(self.kmax_auto).value)
        s.kmax = float(self._w(self.kmax).value)
        s.fft_contrast = tuple(self._w(self.contrast).value)
        s.display += 1

    def _on_external_system(self, event):
        """The system was replaced elsewhere (example, result of an inference): rebuild the editors."""
        if self._busy:
            return
        self._busy = True
        try:
            self.set_editors(event.new)
            self._w(self.order).value = event.new.order
            self._w(self.work_function).value = event.new.work_function
            self._w(self.size).value = round(self.state.size / 10.0, 4)
            if self.state.pixels in self._w(self.pixels).options:
                self._w(self.pixels).value = self.state.pixels
        finally:
            self._busy = False
        self._update_summary()

    def _on_version(self, event):
        """Parameters changed elsewhere (Explore): show the new angles and amplitudes in the editors."""
        if self._busy:
            return
        self._busy = True
        try:
            for e in self.editors:
                try:
                    layer = self.state.system.layer(e.value("name"))
                except KeyError:
                    continue
                e._busy = True
                try:
                    if layer.tie is None and abs(e.value("angle") - layer.angle) > 1e-9:
                        e.set("angle", float(layer.angle))
                    if abs(e.value("amplitude") - layer.amplitude) > 1e-12:
                        e.set("amplitude", float(layer.amplitude))
                finally:
                    e._busy = False
        finally:
            self._busy = False
        self._update_summary()

    def _on_preset(self, event):
        system, settings = load_system(self._w(self.preset).value)
        self.state.set_system(system, size=settings["size"], pixels=settings["pixels"])

    def _on_upload(self, event):
        if not event.new:
            return
        text = event.new.decode("utf-8", errors="replace")
        name = self._w(self.upload).filename or "system.yaml"
        try:
            if name.lower().endswith(".json"):
                d = json.loads(text)
            else:
                import yaml
                d = yaml.safe_load(text)
            if isinstance(d, dict) and "lattices" in d and "layers" not in d:
                system = Heterostructure.from_fit(d)
                settings = {}
            else:
                system = Heterostructure.from_dict(d)
                settings = d.get("image") or {}
        except Exception as err:
            self._show_error(f"could not read {name}: {err}")
            return
        self._show_error("")
        self.state.set_system(system, size=settings.get("size"), pixels=settings.get("pixels"))

    def _yaml(self):
        text = self.state.system.to_yaml(image={"size": self.state.size, "pixels": self.state.pixels})
        return io.BytesIO(text.encode("utf-8"))

    def _update_summary(self):
        text = self.state.system.summary()
        dx = self.state.size / self.state.pixels
        text += (f"\n  scan: {self.state.size / 10:.2f} nm, {self.state.pixels} px (pixel {dx:.3f} Å, "
                 f"Nyquist {np.pi / dx:.2f} 1/Å)")
        self.summary.object = "```\n" + text + "\n```"
