"""
Interactive platform of mylattice (Panel, in the web browser):

    mylattice-gui                 (or python -m mylattice.gui)    opens the app in your browser

In a Jupyter notebook:

    from mylattice import gui
    gui.notebook()                 # once per notebook
    gui.app()                      # the whole app inline
    gui.explore(system)            # only the manual exploration of a Heterostructure

Needs the GUI extras: pip install "mylattice[gui]" (and "mylattice[gui,ml]" for the inference).
"""
try:
    import panel  # noqa: F401
except ImportError as err:                                   # pragma: no cover
    raise ImportError('the mylattice GUI needs Panel: pip install "mylattice[gui]"') from err

from .app import app, create_app, explore, notebook  # noqa: E402,F401
