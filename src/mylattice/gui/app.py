"""The app: a page per step (System, Explore, Inference, Help) around one AppState."""
import panel as pn

from .help import SECTIONS
from .state import AppState

EXTENSIONS = ("tabulator",)
_extension_loaded = False


def _extension():
    global _extension_loaded
    if not _extension_loaded:
        pn.extension(*EXTENSIONS, notifications=True, sizing_mode="fixed")
        _extension_loaded = True


class App:
    """All pages of one session."""

    def __init__(self, state=None):
        from .pages.explore import ExplorePage
        from .pages.system import SystemPage
        self.state = state or AppState()
        self.system = SystemPage(self.state)
        self.explore = ExplorePage(self.state)
        pages = [("1 · System", self.system.view), ("1.1 · Explore", self.explore.view)]
        try:
            from .pages.inference import InferencePage
            self.inference = InferencePage(self.state, self)
            pages.append(("1.2 · Inference", self.inference.view))
        except ImportError as err:                       # torch or another optional dependency missing
            self.inference = None
            pages.append(("1.2 · Inference", pn.pane.Alert(f"The inference needs PyTorch: pip install "
                                                           f"\"mylattice[gui,ml]\" ({err})", alert_type="warning")))
        from .pages.help_page import help_view
        pages.append(("Help", help_view()))
        self._titles = [title for title, _ in pages]
        self.tabs = pn.Tabs(*pages, dynamic=False, sizing_mode="stretch_width")
        self.sidebar_summary = pn.pane.Markdown("", sizing_mode="stretch_width",
                                                styles={"font-size": "0.85em"})
        self.state.param.watch(lambda e: self._update_sidebar(), ["version", "result", "image", "network"])
        self._update_sidebar()

    def show_page(self, name):
        for i, title in enumerate(self._titles):
            if name in title:
                self.tabs.active = i
                return

    def _update_sidebar(self):
        s = self.state
        lines = [f"**System:** {s.system.name or 'custom'}",
                 *[f"- {l.name} ({l.lattice_type}{', CDW of ' + l.tie['to'] if l.tie else ''})" for l in s.system.layers],
                 f"- order {s.system.order}, β {s.system.beta:.3g}, γ {s.system.gamma:.3g}, z {s.system.z:.3g} Å",
                 f"- scan {s.size / 10:.2f} nm, {s.pixels} px"]
        if s.image is not None:
            h, w = s.image.size
            lines.append(f"\n**Data:** {s.image.meta.get('path', '').split('/')[-1]} ({w / 10:.1f} nm)")
        if s.network is not None:
            lines.append(f"\n**Network:** {s.network.name}")
        if s.result is not None:
            m = s.result.metrics
            lines.append(f"\n**Result:** {s.result.stage}, correlation {m['real_space_corr']:.2f} (real space), "
                         f"{m['log_fft_corr']:.2f} (FFT)")
        self.sidebar_summary.object = "\n".join(lines)

    def template(self):
        intro = pn.pane.Markdown(SECTIONS["workflow"].strip(), sizing_mode="stretch_width",
                                 styles={"font-size": "0.85em"})
        return pn.template.FastListTemplate(
            title="mylattice: high-order moiré modulations", sidebar=[self.sidebar_summary, pn.layout.Divider(), intro],
            main=[self.tabs], accent="#1f5fa8", header_background="#1f5fa8", sidebar_width=300,
            main_max_width="1500px")


def create_app():
    """The page served by `mylattice-gui` (one App per browser session)."""
    _extension()
    return App().template()


def app(state=None):
    """The app inline in a notebook (call notebook() first)."""
    _extension()
    return App(state).tabs


def explore(system, size=100.0, pixels=256):
    """Manual exploration of a Heterostructure inline in a notebook (call notebook() first)."""
    _extension()
    from .pages.explore import ExplorePage
    state = AppState(system=system, size=size, pixels=pixels)
    return ExplorePage(state).view


def notebook():
    """Load the Panel extension in a Jupyter notebook."""
    _extension()
