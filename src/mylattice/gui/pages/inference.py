"""Page 3: machine-learning inference (data, network, results; the training tab is in training.py)."""
import importlib.util
import io
import json
import os
import tempfile
import zipfile

import numpy as np
import panel as pn

from ...analysis import assign_peaks, find_peaks, fourier_power, level
from ...heterostructure import ANGLE_PERIOD, Heterostructure, Layer
from ...io import SCAN_EXTENSIONS, ScanFile, open_scan
from .. import settings
from ..help import info, tip
from ..state import first_order_kmax
from ..views import MapView, harmonic_groups, system_groups
from ..workers import LatestOnly, Task

HAS_TORCH = importlib.util.find_spec("torch") is not None
TORCH_MESSAGE = ('The network inference needs PyTorch, which is not installed: '
                 '`pip install "mylattice[gui,ml]"` (see the installation notes in the README).')


def _w(x):
    return x[0] if isinstance(x, pn.Row) else x


def _fmt(v):
    if v is None:
        return ""
    v = float(v)
    return f"{v:.5g}"


RESIDUAL_CMAP = "coolwarm"                   # diverging, as the residuals of the paper figures
RESIDUAL_RANGE = 0.3                         # colour limits +- this fraction of the peak-to-peak range of the scan


# ------------------------------------------------------------------------------------------------------------- data

class DataTab:
    """Load a scan, choose the channel and size, show it levelled with its FFT, peaks and assignment."""

    def __init__(self, state, page):
        self.state, self.page = state, page
        self.scan = None
        self.file = tip(pn.widgets.FileInput(accept=",".join(SCAN_EXTENSIONS), multiple=False, width=300), "data_file")
        _w(self.file).param.watch(self._on_upload, "value")
        last = settings.load().get("last_path", "")
        self.path = tip(pn.widgets.TextInput(name="or the path of the file on this computer", value=last,
                                             placeholder="full path of the scan file (.sxm, .dat, ...)",
                                             width=420), "data_path")
        self.load = tip(pn.widgets.Button(name="Load", button_type="primary", width=90), "data_load")
        self.load.on_click(self._on_path)
        self.example = tip(pn.widgets.Button(name="Synthetic scan of my system", button_type="light", width=230),
                           "data_example")
        self.example.on_click(self._on_example)
        self.channel = tip(pn.widgets.Select(name="Channel", options=[], width=220), "data_channel")
        self.size = tip(pn.widgets.FloatInput(name="Scan width (nm)", value=10.0, step=0.1, start=0.1, width=150),
                        "data_size")
        self.origin = tip(pn.widgets.Select(name="First row of the file", options=["upper", "lower"], width=150),
                          "data_origin")
        self.colormap = tip(pn.widgets.Select(name="Colormap of the image", width=170,
                                              options=["luminance", "arclength", "Blues_r", "gray", "afmhot",
                                                       "viridis", "inferno", "copper"]), "data_colormap")
        self.cx = tip(pn.widgets.FloatInput(name="region centre x (nm)", value=0.0, step=0.5, width=150), "data_center")
        self.cy = tip(pn.widgets.FloatInput(name="region centre y (nm)", value=0.0, step=0.5, width=150), "data_center")
        self.overlay = tip(pn.widgets.Checkbox(name="circle the harmonics of my system", value=True, width=260),
                           "data_overlay")
        self.show_peaks = tip(pn.widgets.Checkbox(name="detect peaks", value=True, width=130), "data_peaks")
        self.snr = tip(pn.widgets.FloatSlider(name="peak threshold (S/N)", start=3, end=40, step=0.5, value=12,
                                              width=220), "data_snr")
        self.from_peaks = tip(pn.widgets.Button(name="Set my system from these peaks", button_type="success",
                                                width=250), "data_from_peaks")
        self.from_peaks.on_click(self._on_from_peaks)
        self.undo = tip(pn.widgets.Button(name="Undo", button_type="light", width=80, visible=False), "data_undo")
        self.undo.on_click(self._on_undo)
        self.start_report = pn.pane.Markdown("", sizing_mode="stretch_width")
        self._previous = None
        self.meta = pn.pane.Markdown("_no scan loaded_", sizing_mode="stretch_width")
        self.error = pn.pane.Alert("", alert_type="danger", visible=False, sizing_mode="stretch_width")
        self.real = MapView("scan (levelled)", "real", state.cmap_stm, width=420, height=420)
        self.real.on_box_moved = self._on_box_moved
        self.region_text = pn.pane.Markdown("", width=560, styles={"color": "#555"})
        self._moving = False
        self.fft = MapView("its Fourier power", "fft", state.cmap_fft, width=420, height=420)
        self.match = pn.pane.Markdown("", sizing_mode="stretch_width")
        self.assign = pn.pane.DataFrame(None, index=False, sizing_mode="stretch_width",
                                        styles={"max-height": "260px", "overflow-y": "auto", "font-size": "0.85em"})
        for name in ("channel", "size", "origin", "colormap"):
            _w(getattr(self, name)).param.watch(lambda e: self.update_image(), "value")
        for name in ("overlay", "show_peaks", "snr"):
            _w(getattr(self, name)).param.watch(lambda e: self.update_overlays(), "value")
        for name in ("cx", "cy"):
            _w(getattr(self, name)).param.watch(lambda e: self.update_box(), "value")
        state.param.watch(lambda e: self.update_overlays(), ["version", "display"])
        state.param.watch(lambda e: self.update_box(), ["network", "version"])
        self.view = pn.Column(
            info("data"),
            pn.Row(self.file, pn.Column(pn.Spacer(height=8), self.example)),
            pn.Row(self.path, pn.Column(pn.Spacer(height=18), self.load)), self.error,
            pn.Row(self.channel, self.size, self.origin, self.colormap),
            self.meta,
            pn.Row(pn.pane.Bokeh(self.real.fig), pn.pane.Bokeh(self.fft.fig)),
            pn.Row(self.cx, self.cy, self.region_text),
            pn.pane.Markdown("○ circles: the harmonics **predicted by the system of step 1** with its current "
                             "parameters (nothing is fitted here) · × crosses: the peaks **detected** in the FFT of "
                             "the scan", styles={"color": "#555"}),
            pn.Row(self.overlay, self.show_peaks, self.snr),
            pn.Row(self.from_peaks, self.undo), self.start_report,
            pn.pane.Markdown("**Detected peaks** (found in the FFT of the scan alone) and the nearest harmonic of the "
                             "system of step 1. This checks your starting system; it does not infer anything: the "
                             "network or the refinement (Results tab) determine the parameters."),
            self.match, self.assign, sizing_mode="stretch_width")
        self._levelled = None
        self.peak_runner = LatestOnly(self._detect, self._show_peaks, lambda err: self._show_error(f"peaks: {err}"))
        self.start_runner = LatestOnly(self._start, self._started, self._start_failed)

    # .................................................................................... loading
    def _show_error(self, text):
        self.error.object = text
        self.error.visible = bool(text)

    def _on_upload(self, event):
        if not event.new:
            return
        try:
            self.set_scan(open_scan(event.new, filename=_w(self.file).filename))
        except Exception as err:
            self._show_error(f"could not read {_w(self.file).filename}: {err}")

    def _on_path(self, event):
        path = os.path.expanduser(_w(self.path).value.strip().strip('"'))
        if not path:
            return
        try:
            scan = open_scan(path)
        except Exception as err:
            self._show_error(f"could not read {path}: {err}")
            return
        settings.save(last_path=path)
        self.set_scan(scan)

    def _on_example(self, event):
        from ...examples import synthetic_image
        image = synthetic_image(self.state.system, size=self.state.size, pixels=self.state.pixels)
        scan = ScanFile(image.meta["path"], "npz", [image.data], [{"index": 0, "name": "synthetic", "unit": "",
                                                                    "direction": "", "label": "synthetic"}],
                        meta=dict(image.meta, synthetic_of=self.state.system.name or "the system"),
                        fixed_origin="lower", dx=image.dx)
        self.set_scan(scan)

    def set_scan(self, scan):
        self._show_error("")
        self.scan = scan
        self.state.scan = scan
        ch = _w(self.channel)
        self._busy = True
        try:
            ch.options = scan.labels
            preferred = [l for l in scan.labels if l.lower().startswith(("z forward", "topography"))]
            ch.value = preferred[0] if preferred else scan.labels[0]
            width = scan.size_A if scan.size_A is not None else (scan._dx * scan.shape[1] if scan._dx else None)
            if width:
                _w(self.size).value = round(width / 10.0, 4)
            self._file_width = width
            self.origin.visible = scan.fixed_origin is None and scan.kind != "image"
            self.colormap.visible = scan.kind == "image"
        finally:
            self._busy = False
        self.update_image()

    def update_image(self):
        if self.scan is None or getattr(self, "_busy", False):
            return
        scan = self.scan
        width = float(_w(self.size).value) * 10.0
        file_width = getattr(self, "_file_width", None)
        given = None if (file_width and abs(width - file_width) <= 1e-3 * file_width) else width
        try:
            image = scan.image(_w(self.channel).value, scan_size=given, origin=_w(self.origin).value,
                               colormap=_w(self.colormap).value, physical_units=True)
        except Exception as err:
            self._show_error(str(err))
            return
        self._show_error("")
        self.state.image = image
        data = level(image.data)
        self._levelled = data
        logp, kx, ky = fourier_power(data, image.dx, pad=2)
        self._fft = (logp, kx, ky)
        self.real.set_cmap(self.state.cmap_stm)
        self.fft.set_cmap(self.state.cmap_fft)
        self.real.set_real(data, image.dx)
        m = image.meta
        h, w = image.size
        bits = [f"**{os.path.basename(str(m.get('path', scan.name)))}** ({m.get('format', scan.kind)})",
                f"{image.shape[1]} × {image.shape[0]} px, {w / 10:.2f} × {h / 10:.2f} nm "
                f"(pixel {image.dx:.3f} Å; size {m.get('size_source', 'file')})"]
        if np.isfinite(m.get("bias_mV", np.nan)):
            bits.append(f"bias {m['bias_mV']:g} mV")
        if np.isfinite(m.get("setpoint_pA", np.nan)):
            bits.append(f"setpoint {m['setpoint_pA']:.3g} pA")
        if m.get("scan_rotation_deg"):
            bits.append(f"scan rotation {m['scan_rotation_deg']:g}° (angles here are in the image frame)")
        if m.get("unit"):
            bits.append(f"unit {m['unit']}")
        source = os.path.basename(str(m.get("path", scan.name)))
        if scan.meta.get("synthetic_of") or "synthetic" in source.lower():
            bits.append("_a synthetic scan simulated from a model: when that model is your system of step 1 (as for "
                        "the examples), its peaks coincide with the circles by construction_")
        self.meta.object = " · ".join(bits)
        self.update_overlays()
        self.update_box()

    # .................................................................................... overlays
    def kmax(self):
        image = self.state.image
        nyquist = np.pi / image.dx
        first = first_order_kmax(self.state.system)
        return float(min(nyquist, 1.3 * first)) if first > 0 else float(nyquist)

    def update_overlays(self):
        image = self.state.image
        if image is None or self._levelled is None:
            return
        kmax = self.kmax()
        logp, kx, ky = self._fft
        self.fft.set_fft(logp, kx, ky, kmax, self.state.fft_contrast)
        system = self.state.system
        if _w(self.overlay).value:
            self.fft.set_circles(system_groups(system, system.peaks(min_amplitude=0.005, max_q=kmax), kmax))
            self.fft.show_circles(True)
        else:
            self.fft.show_circles(False)
        if _w(self.show_peaks).value:
            self.peak_runner.submit((image, float(_w(self.snr).value), kmax, system.copy()))
        else:
            self.fft.set_marks([], [])
            self.assign.object = None
            self.match.object = ""

    @staticmethod
    def _detect(args):
        """Measured peaks and their assignment (in a worker thread)."""
        image, snr, kmax, system = args
        peaks = find_peaks(image, snr=snr, kmax=kmax)
        if not len(peaks):
            return None, None
        rows = assign_peaks(peaks, system.harmonics(min_amplitude=1e-3, max_q=kmax))
        import pandas as pd
        from .explore import LATTICE_CONSTANT, ROW_SPACING, _lattice_constant
        consts = [_lattice_constant(system, r) for r in rows]
        table = pd.DataFrame({
            "|k| (1/Å)": [round(r["q"], 4) for r in rows], ROW_SPACING: [round(r["period"], 3) for r in rows],
            LATTICE_CONSTANT: ["" if a is None else round(a, 3) for a in consts],
            "angle (°)": [round(r["angle"], 2) for r in rows], "S/N": [round(r["snr"], 1) for r in rows],
            "nearest harmonic of the system": [r["label"] for r in rows],
            "offset (1/Å)": ["" if not np.isfinite(r["distance"]) else round(r["distance"], 4) for r in rows],
            "order": [r.get("order", "") for r in rows], "kind": [r.get("kind", "") for r in rows]})
        matched = sum(1 for r in rows if r["label"] != "unassigned")
        tol = 2.5 * peaks.resolution
        text = (f"{matched} of {len(rows)} detected peaks lie within {tol:.3f} 1/Å (2.5 FFT pixels) of a harmonic of "
                f"the system of step 1.")
        if matched < len(rows):
            text += (" Unassigned peaks: the system needs other parameters (run the network) or another lattice, or "
                     "they are noise or artifacts.")
        return peaks.q_vectors, (table, text)

    def _show_peaks(self, result):
        q, found = result
        if q is None or not _w(self.show_peaks).value:
            self.fft.set_marks([], [])
            self.assign.object = None
            self.match.object = "" if q is not None or not _w(self.show_peaks).value else "_no peak detected_"
            return
        table, text = found
        self.fft.set_marks(np.r_[q[:, 0], -q[:, 0]], np.r_[q[:, 1], -q[:, 1]])
        self.assign.object = table
        self.match.object = text

    # .................................................................................... system from the peaks
    def _on_from_peaks(self, event):
        if self.state.image is None:
            self.start_report.object = "_load a scan first_"
            return
        self.from_peaks.disabled = True
        self.start_report.object = "_reading the lattices off the peaks ..._"
        self.start_runner.submit(self.state.image, self.state.system.copy(), float(_w(self.snr).value))

    @staticmethod
    def _start(image, system, snr):
        from ...analysis import start_from_peaks
        found, report = start_from_peaks(image, system, snr=snr)
        return system, found, report

    def _started(self, result):
        before, found, report = result
        self.from_peaks.disabled = False
        self._previous = before
        self.undo.visible = True
        self.state.set_system(found, size=self.state.size, pixels=self.state.pixels)
        lines = []
        for r in report:
            change = (f"a {r['a_start']:.4f} → {r['a']:.4f} Å, angle {r['angle_start']:.2f}° → {r['angle']:.2f}°")
            if r["method"] == "peaks":
                lines.append(f"- **{r['layer']}**: {change} (from {r['peaks']} of its first-order peaks)")
            elif r["method"] == "moire search":
                lines.append(f"- **{r['layer']}**: no first-order peaks; {change} from the moiré (the model then "
                             f"explains {r['peaks']} peaks)")
            else:
                lines.append(f"- **{r['layer']}**: no peaks found, kept as it was")
        explained = report[0]["explained"] if report else 0.0
        lines.append(f"\nThe new system explains {100 * explained:.0f} % of the peak strength (orders up to 3). Check "
                     f"the circles, then refine it (Network tab: *No network: refine my system*) or run a network. "
                     f"Amplitudes, β, γ and z are unchanged: the refinement fits them.")
        self.start_report.object = "\n".join(lines)

    def _start_failed(self, err):
        self.from_peaks.disabled = False
        self.start_report.object = f"**could not read the lattices off the peaks:** {err}"

    def _on_undo(self, event):
        if self._previous is None:
            return
        self.state.set_system(self._previous, size=self.state.size, pixels=self.state.pixels)
        self._previous = None
        self.undo.visible = False
        self.start_report.object = "_the previous system is back_"

    # .................................................................................... region to analyse
    def region_size(self):
        """Side (Angstrom) of the square region to analyse: the field of view of the chosen network, otherwise the
        scan size of page 1; None: the whole scan (no network, and page 1 is not smaller than the scan)."""
        if self.state.network is not None:
            return float(self.state.network.field_of_view)
        image = self.state.image
        if image is None or self.state.size >= 0.995 * min(image.size):
            return None
        return float(self.state.size)

    def center(self):
        """Centre (x, y) of the region (Angstrom from the centre of the scan), kept inside the scan."""
        x, y = float(_w(self.cx).value or 0.0), float(_w(self.cy).value or 0.0)
        size, image = self.region_size(), self.state.image
        if size is None or image is None:
            return (0.0, 0.0)
        h, w = image.size
        # limits in nm, rounded towards the centre
        lx, ly = (np.floor(max(0.5 * (side - size), 0.0) * 100.0) / 1000.0 for side in (w, h))
        return (float(np.clip(x, -lx, lx)) * 10.0, float(np.clip(y, -ly, ly)) * 10.0)

    def fit_region(self):
        """Arguments of refine_from_system for the region of the square ({}: the whole scan, also when the chosen
        network needs more than the scan has)."""
        size = self.region_size()
        if size is None or size > min(self.state.image.size) * (1 + 1e-6):
            return {}
        return {"center": self.center(), "size": size}

    def _set_center(self, cx, cy):
        self._moving = True
        try:
            _w(self.cx).value, _w(self.cy).value = round(cx / 10.0, 3), round(cy / 10.0, 3)
        finally:
            self._moving = False

    def _on_box_moved(self, x, y):
        """The square was dragged on the scan (the box itself is already there)."""
        self._set_center(x, y)

    def update_box(self):
        if self._moving:
            return
        image, net, size = self.state.image, self.state.network, self.region_size()
        if image is None:
            self.real.set_box()
            self.region_text.object = ""
            return
        h, w = image.size
        if size is None:
            self.real.set_box()
            self.region_text.object = (f"**The whole scan is analysed**: the scan size of page 1 "
                                       f"({self.state.size / 10:.2f} nm) is not smaller than this scan. Reduce it there "
                                       f"to analyse only a region.")
            return
        if size > min(h, w) * (1 + 1e-6):
            self.real.set_box(0.0, 0.0, size)
            self.region_text.object = (f"⚠ the network *{net.name}* needs a region of {size / 10:.2f} nm, larger than "
                                       f"this scan. Choose another network, or refine your system without one (it "
                                       f"then uses the whole scan).")
            return
        cx, cy = self.center()
        self._set_center(cx, cy)
        self.real.set_box(cx, cy, size, limits=(-w / 2, w / 2, -h / 2, h / 2))
        what = (f"the field of view of the network *{net.name}*" if net is not None else
                "the scan size of page 1 · System, until you choose a network")
        self.region_text.object = (f"**Dashed square: the {size / 10:.2f} nm region that is analysed** ({what}). Drag it, "
                                   f"or type its centre, to a clean area of the scan.")


# ------------------------------------------------------------------------------------------------------------- network

def _default_folders():
    from ...ml.networks import default_folders
    folders = [os.path.normpath(f) for f in default_folders()]
    for f in settings.load().get("network_folders", []):
        f = os.path.normpath(f)
        if f not in folders:
            folders.append(f)
    return folders


def system_of_network(info):
    """A Heterostructure with the lattices of a network (centres of its priors): matches the network."""
    from ...ml.networks import nominal_system
    return nominal_system(info)


class NetworkTab:
    """Trained networks found on this computer, and whether they fit the scan and the system."""

    def __init__(self, state, page):
        self.state, self.page = state, page
        self.infos = []
        self.folders = tip(pn.widgets.TextAreaInput(name="Folders with networks (one per line)",
                                                    value="\n".join(_default_folders()), height=110, width=620),
                           "net_folders")
        self.rescan = tip(pn.widgets.Button(name="Search again", button_type="light", width=130), "net_add_folder")
        self.rescan.on_click(lambda e: self.scan())
        self.choice = tip(pn.widgets.Select(name="Network", options=[], width=320), "net_table")
        _w(self.choice).param.watch(lambda e: self.show_details(), "value")
        self.use = tip(pn.widgets.Button(name="Use this network", button_type="primary", width=160), "net_use")
        self.use.on_click(self._on_use)
        self.verify = tip(pn.widgets.Button(name="Verify checksum", button_type="light", width=140), "net_verify")
        self.verify.on_click(self._on_verify)
        self.adopt = tip(pn.widgets.Button(name="Use its lattices as my system", button_type="light", width=230),
                         "net_adopt")
        self.adopt.on_click(self._on_adopt)
        self.refine_system = tip(pn.widgets.Button(name="No network: refine my system", button_type="warning",
                                                   width=240), "net_refine_system")
        self.refine_system.on_click(lambda e: self.page.results.run_system_fit())
        self.overview = pn.pane.DataFrame(None, index=False, sizing_mode="stretch_width",
                                          styles={"font-size": "0.85em"})
        self.details = pn.pane.Markdown("", sizing_mode="stretch_width")
        from ...ml.networks import documents_networks_folder
        self.paper_hint = pn.pane.Alert(
            "**The networks of the paper** (Fig. 1 bilayer, NiBr₂/HOPG, SnTe/NbSe₂, TaSe₂/HOPG) are not part of the "
            "code: download them from [Zenodo](https://doi.org/10.5281/zenodo.25234341). Unpack them into "
            f"`{documents_networks_folder()}` (found automatically; press *Search again*), or add the folder "
            "where they are as a new line above: it is remembered.",
            alert_type="info", sizing_mode="stretch_width")
        self.chosen = pn.pane.Markdown("_no network chosen_")
        state.param.watch(lambda e: self.refresh_checks(), ["image", "version"])
        self.view = pn.Column(info("network"), pn.Row(self.folders, pn.Column(pn.Spacer(height=24), self.rescan)),
                              self.paper_hint, self.overview, pn.Row(self.choice, pn.Column(pn.Spacer(height=18),
                                                                           pn.Row(self.use, self.verify, self.adopt))),
                              self.details, self.chosen, pn.layout.Divider(), self.refine_system,
                              sizing_mode="stretch_width")
        self.scan()

    def folder_list(self):
        out = []
        for f in _w(self.folders).value.splitlines():
            f = os.path.normpath(os.path.expanduser(f.strip().strip('"'))) if f.strip() else ""
            if f and f not in out:
                out.append(f)
        return out

    def scan(self):
        from ...ml.networks import default_folders, scan
        folders = self.folder_list()
        _w(self.folders).value = "\n".join(folders)
        defaults = [os.path.normpath(f) for f in default_folders(environment=False)]
        extra = [f for f in folders if f not in defaults]               # remembered for the next sessions
        settings.save(network_folders=extra)
        try:
            self.infos = scan(folders)
        except Exception as err:
            self.details.object = f"**error while searching for networks:** {err}"
            self.infos = []
        _w(self.choice).options = {i.name: i.name for i in self.infos}
        self.refresh_checks()

    def info(self):
        name = _w(self.choice).value
        return next((i for i in self.infos if i.name == name), None)

    def refresh_checks(self):
        from ...ml.networks import check
        import pandas as pd
        rows = []
        self._checks = {}
        for i in self.infos:
            try:
                c = check(i, image=self.state.image, system=self.state.system)
            except Exception as err:
                c = None
                status = f"? ({err})"
            else:
                status = {"ok": "✓ fits", "warning": "⚠ usable", "error": "✗ does not fit"}[c.level]
            self._checks[i.name] = c
            steps = "" if i.steps is None else f"{int(i.steps):,}".replace(",", " ")
            rows.append({"network": i.name, "lattices": ", ".join(f"{n} ({t})" for n, t, _ in i.lattices),
                         "order": i.order, "field of view (nm)": round(i.field_of_view / 10, 2),
                         "pixel (Å)": round(i.pixel_size, 4),
                         "training steps": steps + (" (test only)" if i.short_training else ""),
                         "calibrated": "yes" if i.calibration else "no", "fits your scan and system": status})
        self.overview.object = pd.DataFrame(rows) if rows else None
        paper = any(i.source == "release" for i in self.infos)
        self.paper_hint.visible = not paper
        if not self.infos:
            self.details.object = ("_No trained network found in these folders._ Add the folder of the paper networks "
                                   "(it contains manifest.json), train one in the next tab, or refine your system "
                                   "directly (button below).")
        else:
            usable = [i for i in self.infos if self._checks.get(i.name) is not None and self._checks[i.name].usable]
            usable.sort(key=lambda i: i.short_training)             # a pilot network only if nothing else fits
            if usable and (_w(self.choice).value not in [u.name for u in usable]):
                _w(self.choice).value = usable[0].name
            self.show_details()

    def show_details(self):
        i = self.info()
        if i is None:
            return
        c = getattr(self, "_checks", {}).get(i.name)
        lines = [i.summary()]
        if c is not None:
            for level, message in c.messages:
                lines.append(f"- {'✓' if level == 'ok' else '⚠' if level == 'warning' else '✗'} {message}")
        self.details.object = "\n".join(lines)

    def _on_use(self, event):
        i = self.info()
        if i is None:
            return
        self.state.network = i
        c = getattr(self, "_checks", {}).get(i.name)
        warn = "" if c is None or c.usable else " (it does not fit the scan: see above)"
        self.chosen.object = f"**chosen:** {i.name}{warn}"
        self.page.results.update_buttons()

    def _on_verify(self, event):
        from ...ml.networks import verify
        i = self.info()
        if i is None:
            return
        result = verify(i)
        text = {True: "✓ checksum matches", False: "✗ checksum does NOT match: do not use this file",
                None: "no checksum recorded for this network"}[result]
        self.details.object += f"\n\n**{text}**"

    def _on_adopt(self, event):
        i = self.info()
        if i is None:
            return
        self.state.set_system(system_of_network(i), size=i.field_of_view, pixels=i.pixels)
        self.refresh_checks()


# ------------------------------------------------------------------------------------------------------------- results

class ResultsTab:
    """Run the network (default) and the refinement; show reconstruction, FFTs and the parameters."""

    def __init__(self, state, page):
        self.state, self.page = state, page
        self.run = tip(pn.widgets.Button(name="Run network", button_type="primary", width=150), "run_network")
        self.refine = tip(pn.widgets.Button(name="Refine (1–2 min)", button_type="success", width=160), "run_refine")
        self.cancel = tip(pn.widgets.Button(name="Cancel", button_type="danger", width=90), "cancel")
        self.run.on_click(lambda e: self.run_network())
        self.refine.on_click(lambda e: self.run_refine())
        self.cancel.on_click(lambda e: self.task.stop())
        self.bar = pn.indicators.Progress(value=0, max=100, width=320, visible=False, bar_color="primary")
        self.status = pn.pane.Markdown("", width=520)
        self.task = Task(self.bar, self.status, buttons=[self.run, self.refine])
        self.kind = tip(pn.widgets.RadioButtonGroup(name="show", options=["reconstruction", "residual"],
                                                    value="reconstruction", button_type="light"), "res_view")
        self.circles = tip(pn.widgets.Checkbox(name="circle the harmonics", value=True, width=170), "res_circles")
        self.orders = tip(pn.widgets.CheckButtonGroup(options=[1, 2, 3, 4, 5, 6, 7], value=[1, 2, 3, 4, 5, 6, 7],
                                                      button_type="light"), "orders_shown")
        self.peaks = tip(pn.widgets.Checkbox(name="measured peaks", value=False, width=140), "res_peaks")
        for name in ("kind", "circles", "orders", "peaks"):
            _w(getattr(self, name)).param.watch(lambda e: self.redraw(), "value")
        self.view_note = pn.pane.Markdown("", width=820, styles={"color": "#555"})
        self.exp_real = MapView("scan (network region, levelled)", "real", state.cmap_stm, width=400, height=400)
        self.model_real = MapView("reconstruction", "real", state.cmap_stm, width=400, height=400)
        self.exp_fft = MapView("FFT of the scan", "fft", state.cmap_fft, width=400, height=400)
        self.model_fft = MapView("FFT of the reconstruction", "fft", state.cmap_fft, width=400, height=400)
        self.table = pn.pane.DataFrame(None, index=False, sizing_mode="stretch_width", styles={"font-size": "0.9em"})
        self.metrics = pn.pane.Markdown("", sizing_mode="stretch_width")
        self.explore = tip(pn.widgets.Button(name="Open the model in Explore", button_type="primary", width=230),
                           "res_explore")
        self.explore.on_click(self._on_explore)
        self.zip = tip(pn.widgets.FileDownload(callback=self._zip, filename="inference.zip",
                                               label="All results (zip)", button_type="light", width=170), "res_save")
        self.json = tip(pn.widgets.FileDownload(callback=self._json, filename="fit.json", label="Parameters (fit.json)",
                                                button_type="light", width=190), "res_json")
        self.notice = pn.pane.Alert(TORCH_MESSAGE, alert_type="warning", visible=not HAS_TORCH)
        self.view = pn.Column(
            info("results"), self.notice,
            pn.Row(self.run, self.refine, self.cancel, pn.Column(self.bar, self.status)),
            pn.Row(self.kind, self.circles, self.orders, self.peaks),
            pn.Row(pn.pane.Bokeh(self.exp_real.fig), pn.pane.Bokeh(self.model_real.fig)),
            pn.Row(pn.pane.Bokeh(self.exp_fft.fig), pn.pane.Bokeh(self.model_fft.fig)),
            self.view_note,
            self.metrics,
            tip(pn.pane.Markdown("**Inferred parameters** (68 % intervals)"), "res_table"), self.table,
            pn.Row(self.explore, self.json, self.zip), sizing_mode="stretch_width")
        self.update_buttons()

    def update_buttons(self):
        result = self.state.result
        self.refine.disabled = not (HAS_TORCH and result is not None and result.stage == "network")
        self.run.disabled = not HAS_TORCH

    # .................................................................................... runs
    def _missing(self, need_network=True):
        if not HAS_TORCH:
            return TORCH_MESSAGE
        if self.state.image is None:
            return "load a scan first (Data tab)"
        if need_network and self.state.network is None:
            return "choose a network first (Network tab)"
        return None

    def run_network(self):
        problem = self._missing()
        if problem:
            self.status.object = f"**{problem}**"
            return
        image, info_ = self.state.image, self.state.network
        center = self.page.data.center()
        center = None if center == (0.0, 0.0) else center

        def work(progress, cancel):
            from ...ml.api import infer_network
            return infer_network(image, info_, center=center, progress=progress, cancel=cancel)
        self.page.show_results()
        self.task.start(work, self.show, label="network")

    def run_refine(self):
        result = self.state.result
        if result is None or result.stage != "network":
            self.status.object = "**run the network first**"
            return

        def work(progress, cancel):
            from ...ml.api import refine
            return refine(result, progress=progress, cancel=cancel)
        self.task.start(work, self.show, label="refinement")

    def run_system_fit(self):
        problem = self._missing(need_network=False)
        if problem:
            self.status.object = f"**{problem}**"
            self.page.show_results()
            return
        image, system = self.state.image, self.state.system.copy()
        region = self.page.data.fit_region()

        def work(progress, cancel):
            from ...ml.api import refine_from_system
            return refine_from_system(image, system, progress=progress, cancel=cancel, **region)
        self.page.show_results()
        self.task.start(work, self.show, label="fit of the system")

    # .................................................................................... display
    def show(self, result):
        self.state.result = result
        self.update_buttons()
        self.redraw()
        import pandas as pd
        rows = result.estimates
        self.table.object = pd.DataFrame({
            "parameter": [f"{r['quantity']} {r['layer']}".strip() for r in rows],
            "value": [_fmt(r["value"]) for r in rows],
            "68 % interval": [f"[{_fmt(r['low'])}, {_fmt(r['high'])}]" if r["low"] is not None else "" for r in rows],
            "unit": [r["unit"].replace("A", "Å") if r["unit"] == "A" else r["unit"] for r in rows],
            "source": [r["source"] for r in rows], "note": [r["note"] for r in rows]})
        m = result.metrics
        lines = [f"**{result.stage}** · correlation with the scan: {m['real_space_corr']:.3f} (real space), "
                 f"{m['log_fft_corr']:.3f} (log FFT)"]
        skipped = result.report.get("prior_skipped")
        if skipped:
            lines.append("no network prior on " + ", ".join(skipped) + " (the network estimate is at the edge of its "
                         "training range: the scan differs from the synthetic images)")
        cands = result.report.get("candidates")
        if cands:
            lines.append("moiré twins tried: " + "; ".join(
                f"{c['label']} ({'chosen' if c.get('chosen') else 'misfit ' + format(c.get('misfit', 0), '.2f')})"
                for c in cands))
        if result.stage == "network":
            lines.append("_Refine for the final values (the protocol of the paper)._")
        from ...fitting import unresolved_layers
        dx = float(result.grid.dx)
        cx, cy = result.center or (0.0, 0.0)
        lines.append(f"region: {result.grid.n * dx / 10:.2f} nm centred at ({cx / 10:.2f}, {cy / 10:.2f}) nm · analysis "
                     f"grid: {result.grid.n} px of {dx:.3f} Å (Fourier range up to {0.95 * np.pi / dx:.2f} 1/Å)")
        missing = unresolved_layers(self.state.system, dx)
        if missing:
            names = ", ".join(f"{n} (|g1| = {q:.2f} 1/Å)" for n, q in missing)
            lines.append(f"⚠ the first-order peaks of {names} lie beyond this grid: these lattices enter the fit only "
                         f"through the moiré and the other harmonics. Analyse a smaller scan or region, or a scan with "
                         f"finer pixels.")
        self.metrics.object = "  \n".join(lines)

    def redraw(self):
        result = self.state.result
        if result is None:
            return
        a = result.arrays
        dx = float(result.grid.dx)
        residual = _w(self.kind).value == "residual"
        self.exp_real.set_cmap(self.state.cmap_stm)
        self.model_real.set_cmap(RESIDUAL_CMAP if residual else self.state.cmap_stm)
        for v in (self.exp_fft, self.model_fft):
            v.set_cmap(self.state.cmap_fft)
        self.exp_real.set_real(a["experiment"], dx)
        if residual:                                  # as in the paper: coolwarm, +-30 % of the range of the scan
            span = RESIDUAL_RANGE * float(np.ptp(a["experiment"]))
            self.model_real.set_title("residual")
            self.view_note.object = (f"Residual = scan − reconstruction (colours ±{100 * RESIDUAL_RANGE:.0f} % of the range "
                                     f"of the scan). Its FFT has the grey scale of the scan's FFT: peaks that the model "
                                     f"explains fade; what remains is noise, scan lines, defects, misfit or modulations "
                                     f"that are not in the model.")
            self.model_real.set_real(a["residual"], dx, limits=(-span, span))
        else:
            self.model_real.set_title("reconstruction")
            self.view_note.object = ""
            self.model_real.set_real(a["model"], dx)
        kmax = float(min(np.abs(a["kx"]).max(), np.abs(a["ky"]).max()))
        self.exp_fft.set_fft(a["log_power_experiment"], a["kx"], a["ky"], kmax, self.state.fft_contrast)
        if residual:                                  # on the grey scale of the scan: explained peaks fade
            self.model_fft.set_title("FFT of the residual")
            self.model_fft.set_fft(a["log_power_residual"], a["kx"], a["ky"], kmax, self.state.fft_contrast,
                                   reference=a["log_power_experiment"])
        else:
            self.model_fft.set_title("FFT of the reconstruction")
            self.model_fft.set_fft(a["log_power_model"], a["kx"], a["ky"], kmax, self.state.fft_contrast)
        pk = result.predicted_peaks
        names = [lat.name for lat in result.pspace.system.lattices]
        amp = np.asarray(pk["amplitude"], dtype=float)
        amp = amp / amp.max() if len(amp) and amp.max() > 0 else amp
        types = [lat.lattice_type for lat in result.pspace.system.lattices]
        groups = harmonic_groups(pk["q"], pk["order"], pk["mask"], amp, names, kmax, labels=pk["label"], types=types)
        hidden = set(range(1, 8)) - set(_w(self.orders).value)
        for v in (self.exp_fft, self.model_fft):
            v.set_circles(groups)
            v.show_circles(bool(_w(self.circles).value), hidden)
        q = np.asarray(result.experimental_peaks["q"]).reshape(-1, 2)
        if _w(self.peaks).value and len(q):
            self.exp_fft.set_marks(np.r_[q[:, 0], -q[:, 0]], np.r_[q[:, 1], -q[:, 1]])
        else:
            self.exp_fft.set_marks([], [])

    # .................................................................................... outputs
    def _on_explore(self, event):
        result = self.state.result
        if result is None:
            return
        system = result.system()
        system.drift = None
        system.shifts = None                               # without the registry, equivalent angles are equal:
        for layer in system.layers:                        # show them in [0, period)
            layer.angle = layer.angle % ANGLE_PERIOD.get(layer.lattice_type, 360.0)
        self.state.set_system(system, size=float(result.grid.size), pixels=int(result.grid.n))
        self.page.app.show_page("Explore")

    def _json(self):
        result = self.state.result
        data = json.dumps(result.params if result else {}, indent=1).encode()
        return io.BytesIO(data)

    def _zip(self):
        result = self.state.result
        buf = io.BytesIO()
        if result is None:
            return buf
        with tempfile.TemporaryDirectory() as tmp:
            result.save(tmp)
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                for name in sorted(os.listdir(tmp)):
                    z.write(os.path.join(tmp, name), arcname=name)
        buf.seek(0)
        return buf


# ------------------------------------------------------------------------------------------------------------- page

class InferencePage:
    def __init__(self, state, app):
        self.state, self.app = state, app
        self.data = DataTab(state, self)
        self.network = NetworkTab(state, self)
        self.results = ResultsTab(state, self)
        tabs = [("Data", self.data.view), ("Network", self.network.view)]
        try:
            from .training import TrainingTab
            self.training = TrainingTab(state, self)
            tabs.append(("Train a network", self.training.view))
        except ImportError:
            self.training = None
        tabs.append(("Results", self.results.view))
        self._titles = [t for t, _ in tabs]
        self.tabs = pn.Tabs(*tabs, dynamic=False, sizing_mode="stretch_width")
        self.view = pn.Column(self.tabs, sizing_mode="stretch_width")

    def show_results(self):
        self.tabs.active = self._titles.index("Results")

    def show_training(self):
        if "Train a network" in self._titles:
            self.tabs.active = self._titles.index("Train a network")
