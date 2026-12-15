"""Bokeh image panels of the GUI: real-space maps and Fourier power with toggleable harmonic circles."""
import functools

import numpy as np
import panel as pn
from bokeh.models import BoxAnnotation, ColumnDataSource, HoverTool, LinearColorMapper
from bokeh.plotting import figure

from ..plotting import MEASURED_COLOR, fft_crop, fft_limits, group_colors, group_of, image_limits
from .palettes import palette

EMPTY_CIRCLES = {"x": [], "y": [], "label": [], "q": [], "period": [], "a": [], "amp": [], "kind": []}


def locked(method):
    """
    Run a method that changes the Bokeh models under the lock of the document: in a server session the change is
    put on the next tick of the document (Panel runs widget callbacks without the lock); nested calls and calls
    without a session (notebooks, tests) run at once.
    """
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        doc = pn.state.curdoc
        if getattr(self, "_locked_run", False) or doc is None or getattr(doc, "session_context", None) is None:
            return method(self, *args, **kwargs)

        def run():
            self._locked_run = True
            try:
                method(self, *args, **kwargs)
            finally:
                self._locked_run = False
        try:
            doc.add_next_tick_callback(run)
        except (AttributeError, RuntimeError, ValueError):
            pass                                            # the page was closed
    return wrapper


class MapView:
    """
    One map: a real-space image (kind 'real', axes in Angstrom) or a Fourier power map (kind 'fft', 1/Angstrom),
    with groups of open circles (harmonics) and crosses (measured peaks). Update with set_image / set_circles.
    """

    def __init__(self, title="", kind="real", cmap="Blues_r", width=430, height=430):
        self.kind = kind
        self.source = ColumnDataSource({"image": [np.zeros((2, 2), dtype=np.float32)], "x": [0.0], "y": [0.0],
                                        "dw": [1.0], "dh": [1.0]})
        self.mapper = LinearColorMapper(palette=palette(cmap), low=0.0, high=1.0)
        self.fig = figure(title=title, width=width, height=height, match_aspect=True,
                          tools="pan,wheel_zoom,box_zoom,reset,save", toolbar_location="above",
                          x_axis_label="x (Å)" if kind == "real" else "kx (1/Å)",
                          y_axis_label="y (Å)" if kind == "real" else "ky (1/Å)")
        self.fig.image(image="image", x="x", y="y", dw="dw", dh="dh", source=self.source, color_mapper=self.mapper)
        self.fig.title.text_font_size = "11pt"
        self.fig.grid.visible = False
        self.fig.outline_line_color = "black"
        self.fig.outline_line_width = 1.5
        self.groups = {}                  # label -> (source, renderer)
        self.hover = HoverTool(renderers=[], tooltips=[("", "@label"), ("kind", "@kind"), ("|q|", "@q{0.000} 1/Å"),
                                                       ("row spacing d", "@period{0.000} Å"), ("lattice constant a", "@a"),
                                                       ("amplitude", "@amp{0.0000}")])
        self.fig.add_tools(self.hover)
        self.marks = ColumnDataSource({"x": [], "y": []})
        self.mark_renderer = self.fig.scatter("x", "y", source=self.marks, marker="x", size=7, color=MEASURED_COLOR,
                                              line_width=1.6)
        self.box = BoxAnnotation(visible=False, fill_alpha=0.0, line_color="#e8202a", line_alpha=1.0,
                                 line_width=2.5, line_dash="dashed")
        self._box_movable = {"movable", "resizable", "left_limit"} <= BoxAnnotation.properties()     # recent Bokeh
        self._box_size = (0.0, 0.0)
        self._box_busy = False
        self.on_box_moved = None          # called with the new centre (x, y) when the user drags the box
        if self._box_movable:
            self.box.movable, self.box.resizable = "both", "none"
            self.box.on_change("left", self._box_dragged)
            self.box.on_change("bottom", self._box_dragged)
        self.fig.add_layout(self.box)
        self._circles_visible = True
        self._hidden_orders = set()

    # .................................................................................... image
    @locked
    def set_image(self, data, extent, limits=None):
        """data: 2-D array with row 0 at the bottom; extent (x0, x1, y0, y1); limits (low, high) of the colours."""
        data = np.asarray(data, dtype=np.float32)
        x0, x1, y0, y1 = (float(v) for v in extent)
        self.source.data = {"image": [data], "x": [x0], "y": [y0], "dw": [x1 - x0], "dh": [y1 - y0]}
        if limits is None:
            limits = image_limits(data)
        self.mapper.low, self.mapper.high = float(limits[0]), float(max(limits[1], limits[0] + 1e-12))

    @locked
    def set_real(self, data, dx, limits=None):
        """Real-space map of pixel size dx, centred on 0 (contrast: limits, default the 0.5-99.5 percentiles)."""
        ny, nx = data.shape
        self.set_image(data, (-nx * dx / 2, nx * dx / 2, -ny * dx / 2, ny * dx / 2), limits)

    @locked
    def set_fft(self, log_power, kx, ky, kmax, contrast=(55.0, 99.95), reference=None):
        """Log Fourier power shown in |kx|, |ky| <= kmax. reference: another map on the same k grid whose grey scale is
        used (to compare the two); default: the grey scale of the map itself."""
        crop, kxs, kys = fft_crop(np.asarray(log_power), np.asarray(kx), np.asarray(ky), kmax)
        if crop.size == 0:
            return
        dk = (kxs[-1] - kxs[0]) / max(len(kxs) - 1, 1)
        self.set_image(crop, (kxs[0] - dk / 2, kxs[-1] + dk / 2, kys[0] - dk / 2, kys[-1] + dk / 2),
                       fft_limits(crop if reference is None else
                                  fft_crop(np.asarray(reference), np.asarray(kx), np.asarray(ky), kmax)[0], contrast))
        self.fig.x_range.start, self.fig.x_range.end = -kmax, kmax
        self.fig.y_range.start, self.fig.y_range.end = -kmax, kmax

    @locked
    def set_cmap(self, name):
        self.mapper.palette = palette(name)

    # .................................................................................... circles
    @locked
    def set_circles(self, groups):
        """groups: {label: dict(x, y, color, label, q, period, amp, kind)} (lists); missing labels are emptied."""
        for label, data in groups.items():
            if label not in self.groups:
                source = ColumnDataSource(dict(EMPTY_CIRCLES))
                renderer = self.fig.scatter("x", "y", source=source, marker="circle", size=13, fill_alpha=0.0,
                                            line_color=data["color"], line_width=1.8, legend_label=label)
                self.groups[label] = (source, renderer)
                self.hover.renderers = list(self.hover.renderers) + [renderer]
                self.fig.legend.click_policy = "hide"
                self.fig.legend.label_text_font_size = "8pt"
                self.fig.legend.background_fill_alpha = 0.6
                self.fig.legend.location = "top_right"
                self.fig.legend.spacing = 0
                self.fig.legend.padding = 4
            source, renderer = self.groups[label]
            source.data = {k: list(data[k]) for k in EMPTY_CIRCLES}
            renderer.glyph.line_color = data["color"]
        stale = [label for label in self.groups if label not in groups]
        for label in stale:                                  # e.g. the layers of the previous system: drop them
            _, renderer = self.groups.pop(label)
            self.fig.renderers = [r for r in self.fig.renderers if r is not renderer]
            self.hover.renderers = [r for r in self.hover.renderers if r is not renderer]
        if self.fig.legend:                                  # legend in the order of the groups (order, layer)
            legend = self.fig.legend[0]
            items = {id(item.renderers[0]): item for item in legend.items if item.renderers}
            legend.items = [items[id(self.groups[label][1])] for label in groups if id(self.groups[label][1]) in items]
        # drawing order: the image, the circles from the highest order down (first-order circles on top, not hidden
        # by the satellites around them), then the measured peaks and the box
        circles = [self.groups[label][1] for label in sorted(self.groups, key=lambda l: (-_order_of(l), l))]
        ids = {id(r) for r in circles}
        others = [r for r in self.fig.renderers if id(r) not in ids]
        order = others[:1] + circles + others[1:]
        if [id(r) for r in order] != [id(r) for r in self.fig.renderers]:
            self.fig.renderers = order
        self._apply_visibility()

    @locked
    def show_circles(self, visible=True, hidden_orders=()):
        self._circles_visible = bool(visible)
        self._hidden_orders = set(hidden_orders)
        self._apply_visibility()

    def _apply_visibility(self):
        for label, (_, renderer) in self.groups.items():
            order = _order_of(label)
            renderer.visible = self._circles_visible and order not in self._hidden_orders
        if self.fig.legend:
            self.fig.legend.visible = self._circles_visible and bool(self.groups)

    @locked
    def set_marks(self, x, y):
        self.marks.data = {"x": list(x), "y": list(y)}

    @locked
    def set_title(self, text):
        self.fig.title.text = text

    @locked
    def set_box(self, x=None, y=None, width=None, height=None, limits=None):
        """
        Dashed square (the region to analyse) centred on (x, y); no arguments: remove it. With limits
        (x0, x1, y0, y1) the user can drag it inside them (on_box_moved gets the new centre).
        """
        self._box_busy = True
        try:
            if x is None:
                self.box.visible = False
                return
            w, h = float(width), float(height or width)
            self._box_size = (w, h)
            if self._box_movable:
                self.box.editable = limits is not None
                x0, x1, y0, y1 = limits if limits is not None else (None,) * 4
                self.box.update(left_limit=x0, right_limit=x1, bottom_limit=y0, top_limit=y1)
            self.box.update(left=x - w / 2, right=x + w / 2, bottom=y - h / 2, top=y + h / 2, visible=True)
        finally:
            self._box_busy = False

    def _box_dragged(self, attr, old, new):
        if self._box_busy or self.on_box_moved is None or not self.box.visible:
            return
        w, h = self._box_size
        self.on_box_moved(float(self.box.left) + w / 2, float(self.box.bottom) + h / 2)

    @locked
    def show_marks(self, visible=True):
        self.mark_renderer.visible = bool(visible)


def _order_of(label):
    return 1 if label.startswith("g1") else int(label[1:].split()[0]) if label[1:].split()[0].isdigit() else 0


def harmonic_groups(q, order, mask, amplitude, names, kmax, kinds=None, labels=None, min_amplitude=0.0,
                    max_order=None, types=None):
    """
    Circle groups for MapView.set_circles from a list of harmonics given in a half plane: the peaks are drawn at
    +-q, the first order coloured per layer ('g1 <layer>'), higher orders per order ('g2', 'g3', ...). types: the
    lattice types of the layers (names), for the lattice constant behind each first-order peak (hover).
    """
    from ..heterostructure import lattice_constant_of_peak
    q = np.asarray(q, dtype=float).reshape(-1, 2)
    order = np.asarray(order, dtype=int)
    mask = np.asarray(mask, dtype=int)
    amplitude = np.asarray(amplitude, dtype=float)
    groups = {}
    for i in range(len(q)):
        o = int(order[i])
        if amplitude[i] < min_amplitude or (max_order is not None and o > max_order) or o < 1:
            continue
        layers = [names[l] for l in range(len(names)) if mask[i] >> l & 1]
        label = group_of(o, layers)                     # g1 <layer>, g1 <a>+<b> (shared), g<order>
        color = None
        kind = (kinds[i] if kinds is not None else ("cross" if len(layers) > 1 else "self harmonic" if o > 1 else
                                                    "first order"))
        text = labels[i] if labels is not None else f"{label}: " + " + ".join(layers)
        qa = float(np.hypot(*q[i]))
        g = groups.setdefault(label, {"x": [], "y": [], "label": [], "q": [], "period": [], "a": [], "amp": [],
                                      "kind": [], "color": color, "order": o})
        d = 2 * np.pi / qa if qa > 0 else float("inf")
        a_text = "–"
        if o == 1 and len(layers) == 1 and types is not None:
            a_text = f"{lattice_constant_of_peak(types[names.index(layers[0])], d):.3f} Å"
        for s in (1.0, -1.0):
            x, y = s * q[i, 0], s * q[i, 1]
            if abs(x) <= 0.98 * kmax and abs(y) <= 0.98 * kmax:
                g["x"].append(float(x))
                g["y"].append(float(y))
                g["label"].append(text)
                g["q"].append(qa)
                g["period"].append(d)
                g["a"].append(a_text)
                g["amp"].append(float(amplitude[i]))
                g["kind"].append(str(kind))
    colors = group_colors(list(groups), list(names))   # every group of the figure its own colour
    for label, g in groups.items():
        g["color"] = colors[label]
    return dict(sorted(groups.items(), key=lambda kv: (kv[1]["order"], kv[0])))


def system_groups(system, peaks, kmax, min_amplitude=0.01, max_order=None):
    """Circle groups of the harmonics of a Heterostructure (peaks = Heterostructure.peaks())."""
    names = [layer.name for layer in system.layers]
    return harmonic_groups(peaks["q"], peaks["order"], peaks["lattice_mask"], peaks["amplitude"], names, kmax,
                           kinds=list(peaks["kind"]), min_amplitude=min_amplitude, max_order=max_order,
                           types=[layer.lattice_type for layer in system.layers])
