"""Help page: the workflow, the controls and where to find more."""
import panel as pn

from ..help import SECTIONS, TOOLTIPS


def help_view():
    groups = {"System": "layer_ scan_ pixels order work_function cmap_ kmax fft_ preset load_ save_ add_ remove_ "
                        "duplicate_",
              "Explore": "beta gamma z amplitude_ suggest static_ circles orders_ min_amplitude harmonics_ dyn_ export_",
              "Inference": "data_ net_ run_ cancel res_", "Training": "train_"}
    cards = []
    for title, prefixes in groups.items():
        keys = [k for k in TOOLTIPS if any(k.startswith(p) or k == p for p in prefixes.split())]
        text = "\n".join(f"- **{k.replace('_', ' ')}**: {TOOLTIPS[k]}" for k in keys)
        cards.append(pn.Card(pn.pane.Markdown(text, sizing_mode="stretch_width"), title=f"Controls: {title}",
                             collapsed=True, sizing_mode="stretch_width"))
    return pn.Column(
        pn.pane.Markdown("## How mylattice works\n" + SECTIONS["workflow"]
                         + "\n\n" + SECTIONS["explore"] + "\n\n" + SECTIONS["results"], sizing_mode="stretch_width"),
        *cards,
        pn.pane.Markdown("More: the documentation in `docs/` of the repository (gui.md, model.md, ml_inference.md) "
                         "and the tutorial notebook `tutorials/mylattice_tutorial.ipynb`.", sizing_mode="stretch_width"),
        sizing_mode="stretch_width", max_width=1100)
