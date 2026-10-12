# %% [markdown]
# # mylattice tutorial in Python
#
# The same steps as tutorials/README.md, with the Python interface. Run it cell by cell (the `# %%` lines are
# cells in VS Code and Spyder; in Jupyter, copy the cells into a notebook), or all at once with
# `python tutorial.py`. Figures are saved in tutorial_output/.

# %%
import os

import matplotlib.pyplot as plt

from mylattice import Heterostructure, Layer, analysis

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
OUT = os.path.join(HERE, "tutorial_output")
os.makedirs(OUT, exist_ok=True)

# %% [markdown]
# ## 1. Load the image and list its Fourier peaks
#
# `analysis.load` reads Createc .dat, Nanonis .sxm, .npy/.npz, text matrices (Gwyddion/WSxM export) and
# PNG/JPG screenshots. Give `size=` (Angstrom) when the file does not contain it, and `channel=` for raw files.

# %%
image = analysis.load(os.path.join(HERE, "data", "sample_scan.txt"))
print(image)                                   # pixels, pixel size, field of view
peaks = analysis.find_peaks(image)             # peaks well above the noise of the FFT
print(peaks.to_text(lattice_columns=True))     # with the lattice constant and angle of a hexagonal lattice

# %% [markdown]
# ## 2. Build the model
#
# One `Layer` per primary lattice. `Layer.from_material` takes the lattice type and nominal lattice constant
# from the database (`mylattice.MATERIALS`); `a=` overrides it with your measured value.

# %%
system = Heterostructure(
    [Layer.from_material("graphite", name="HOPG", angle=0.0, amplitude=0.5),   # orientation unknown (step 3)
     Layer.from_material("NiBr2", a=3.36, angle=6.7, amplitude=1.0),            # peaks 3, 5, 6 (measured a)
     Layer.stripe(26.1, angle=66.2, amplitude=0.1)],                           # peak 7
    order=3, beta=1.0, gamma=1.0, z=2.0, name="NiBr2 on HOPG")
print(system.summary())

# %% [markdown]
# ## 3. Find the orientation of HOPG, which is seen only through the moire

# %%
candidates = analysis.search_layer(image, system, "HOPG")
for c in candidates:
    print(f"angle {c['angle']:6.2f} deg: explains {c['explained']} of {c['total']} peaks (score {c['score']:.3f})")
system.layer("HOPG").angle = candidates[0]["angle"]

# %% [markdown]
# ## 4. Identify every measured peak

# %%
result = analysis.compare(image, system, out=os.path.join(OUT, "comparison"))
print(analysis.assignments_to_text(result["assignments"]))
if plt.get_backend().lower() != "agg":           # interactive session: show the figure
    plt.show()                                 # (it is also saved as tutorial_output/comparison/comparison.png)

# %% [markdown]
# The model alone: simulated image, its FFT and the table of all harmonics (order, origin, period).

# %%
sim = system.simulate(size=127.5, pixels=256)
sim.plot()
table = sim.harmonics()
print(table.filter(kind="cross", max_order=2).to_text())     # e.g. only the second-order moire peaks
sim.save(os.path.join(OUT, "simulation"))                     # figure, image (txt/npy), harmonics.csv, system.yaml
system.save(os.path.join(OUT, "my_system.yaml"))              # reuse with the command line: mylattice simulate ...

# %% [markdown]
# ## 5. Refine all parameters against the image (needs PyTorch, about one minute)

# %%
try:
    from mylattice.fitting import fit_image
    fitted = fit_image(system, os.path.join(HERE, "data", "sample_scan.txt"), out=os.path.join(OUT, "fit"))
    truth = Heterostructure.from_file(os.path.join(HERE, "data", "sample_scan_truth.yaml"))
    for lt, lf in zip(truth.layers, fitted.layers):
        print(f"{lt.name:7s} a: true {lt.a:.4f}, fitted {lf.a:.4f} A;  angle: true {lt.angle:.3f}, "
              f"fitted {lf.angle:.3f} deg")
except ImportError as err:
    print(err)
