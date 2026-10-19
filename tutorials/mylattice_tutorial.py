# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # mylattice: high-order moiré modulations in STM images
#
# This notebook shows, step by step, how **mylattice** models the STM images of van der Waals heterostructures,
# how to read the Fourier transform (FFT) of a scan with it, and how to infer all the parameters of the model from
# a measurement with the neural networks of the paper. It takes about 20 minutes. Run the cells one by one
# (Shift + Enter).
#
# Contents
# 1. The model in a few equations
# 2. Building a heterostructure
# 3. Simulated image, FFT and the table of harmonics
# 4. What the parameters do: order N, nonlinearity β, coupling γ, vacuum decay z
# 5. The twist angle and the moiré period
# 6. A measured image: peaks, hidden layers and the assignment of every peak
# 7. Raw STM files (Nanonis, Createc) and their channels
# 8. Machine-learning inference: network estimate and refinement
# 9. Without a network: refining your own model
# 10. The interactive platform (GUI)
#
# Install (once): `pip install "mylattice[gui,ml,notebook]"` in the mylattice folder (see the README).

# %%
import os

import matplotlib.pyplot as plt
import numpy as np

import mylattice
from mylattice import Heterostructure, Layer, analysis
from mylattice.plotting import mark_harmonics, show_fft, show_image

HERE = os.path.dirname(os.path.abspath("__file__"))
REPO = os.path.dirname(HERE)
FAST = os.environ.get("MYLATTICE_FAST") == "1"          # quick mode for automatic tests
print("mylattice", mylattice.__version__)

# %% [markdown]
# ## 1. The model in a few equations
#
# A heterostructure is described by its **primary lattices** ℓ = I, II, … (atomic lattices, charge density
# waves, stripe orders). Each contributes a plane-wave field built from its first-order wavevectors
# **g**₁ˡ ∈ 𝒢ˡ (and its basis positions τ):
#
# $$\phi_\ell(\mathbf r)=\frac{A_\ell}{2}\sum_{\mathbf g_1\in\mathcal G^\ell}\sum_{\boldsymbol\tau}
# e^{i\mathbf g_1\cdot(\mathbf r-\boldsymbol\tau)},\qquad \Phi=\sum_\ell\phi_\ell .$$
#
# Products of n fields generate the wavevectors of order n, **g**ₙ = **g**₁ + **g**₁′ + … (n terms). Products
# within one lattice are its harmonics (*self* terms, $S_n=\sum_\ell\phi_\ell^n$); products that mix lattices are
# the moiré and the satellites (*cross* terms, $C_n=\Phi^n-S_n$). The density is
#
# $$\phi(\mathbf r)=\gamma\,F(\Phi)+(1-\gamma)\sum_\ell F(\phi_\ell),\qquad F(x)=\frac{e^{\beta x}-1}{\beta}
# \;\;\Longrightarrow\;\;\phi=\sum_{n=1}^{N}\frac{\beta^{n-1}}{n!}\left[S_n+\gamma C_n\right].$$
#
# * **β** (nonlinearity) sets how fast the higher orders decrease;
# * **γ** (coupling) weighs the cross against the self terms: 1 = one common nonlinear response, > 1 enhanced
#   interference, < 1 partly separate channels, 0 = no moiré;
# * every Fourier component of wavevector **q** is damped by the **vacuum decay**
#   $D(q)=\exp[-z(\sqrt{4\kappa^2+q^2}-2\kappa)]$, with z an effective tip–sample distance.
#
# Conventions: wavevectors in radians per Ångström (q = 2π/period); angles in degrees, counterclockwise from the
# x axis of the image.

# %% [markdown]
# ## 2. Building a heterostructure
#
# One `Layer` per primary lattice. `Layer.from_material` takes the lattice type and the lattice constant from the
# database of 2D materials (`a=` replaces it, e.g. with the value measured in your image); `Layer.stripe` is a
# one-dimensional modulation; `Layer.superstructure` is a commensurate superstructure (a CDW) that follows the
# geometry of its parent.

# %%
print(", ".join(sorted(mylattice.MATERIALS)[:40]), "...")      # the database (see `mylattice materials`)

# %%
system = Heterostructure(
    [Layer.from_material("graphite", name="HOPG", angle=11.18, amplitude=0.45),
     Layer.from_material("NiBr2", a=3.36, angle=6.62, amplitude=1.0),
     Layer.stripe(26.6, angle=64.4, amplitude=0.05)],
    order=3, beta=6.0, gamma=1.1, z=4.1, name="NiBr2 on HOPG")
print(system.summary())

# %% [markdown]
# A superstructure: the √13 × √13 star-of-David CDW of 1T-TaSe₂, tied to the TaSe₂ lattice (rotate TaSe₂ and the
# CDW follows).

# %%
tase2 = Layer.from_material("TaSe2-1T", name="TaSe2", a=3.4665, angle=28.84, amplitude=0.23)
tase2_system = Heterostructure(
    [Layer.from_material("graphite", name="HOPG", a=2.4456, angle=29.79, amplitude=0.42), tase2,
     Layer.superstructure(tase2, kind="sqrt13", name="CDW", amplitude=1.0)],
    order=4, beta=1.07, gamma=10.9, z=6.5, name="TaSe2 on HOPG")
print(tase2_system.summary())

# %% [markdown]
# Systems can be saved to (and read from) short YAML files, which the command line and the GUI also use:

# %%
print(system.to_yaml(image={"size": 127.5, "pixels": 256}))

# %% [markdown]
# ## 3. Simulated image, FFT and the table of harmonics
#
# `simulate` evaluates the exact Fourier spectrum of the model on a square field of view; `plot` shows the image and
# its Fourier power with every harmonic circled: first order coloured per layer, higher orders by order (g₂ green,
# g₃ yellow, …).

# %%
sim = system.simulate(size=127.5, pixels=256)
fig = sim.plot()
plt.show()

# %% [markdown]
# The table of harmonics tells which combination of primary wavevectors produces every peak. `label` gives the
# integer combination, e.g. `HOPG(1,0) + NiBr2(-1,0)` is **b**₁(HOPG) − **b**₁(NiBr₂): a moiré wavevector.

# %%
table = sim.harmonics(min_amplitude=0.01)
print(table.to_text(15))
print("\nonly the cross (moiré) terms up to third order:")
print(table.filter(kind="cross", max_order=3).to_text(8))

# %% [markdown]
# ## 4. What the parameters do
#
# The same system with one parameter changed at a time (FFTs, same range). **Order N**: each order adds a new
# family of peaks. **γ**: with γ = 0 the moiré peaks disappear; larger γ makes them stronger. **β**: stronger
# higher orders. **z**: the vacuum decay damps the short periods (the atomic peaks at large |q|) much more than the
# long ones (the moiré near the centre).

# %%
def fft_panel(ax, s, title, kmax=3.9):
    sm = s.simulate(size=127.5, pixels=128 if FAST else 256)
    logp, kx, ky = sm.fft()
    show_fft(ax, logp, kx, ky, kmax)
    mark_harmonics(ax, sm.harmonics(min_amplitude=0.01), [l.name for l in s.layers], kmax, legend=False)
    ax.set_title(title, fontsize=9)


variations = [("order N = 1", dict(order=1)), ("N = 2", dict(order=2)), ("N = 3", dict(order=3)),
              ("γ = 0 (no cross terms)", dict(gamma=0.0)), ("γ = 1", dict(gamma=1.0)), ("γ = 4", dict(gamma=4.0)),
              ("β = 1", dict(beta=1.0)), ("β = 6", dict(beta=6.0)), ("z = 0 (no decay)", dict(z=0.0))]
fig, axs = plt.subplots(3, 3, figsize=(10, 10))
for ax, (title, change) in zip(axs.flat, variations):
    fft_panel(ax, system.copy(**change), title)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 5. The twist angle and the moiré period
#
# The moiré of two lattices is the difference of their wavevectors, so its period changes quickly with the twist.
# `mylattice.heterostructure.moire` gives the longest moiré period of a pair of layers.

# %%
from mylattice.heterostructure import moire

twists = np.linspace(-6, 6, 241)
periods = []
for t in twists:
    s = system.copy()
    s.layer("HOPG").angle = s.layer("NiBr2").angle + t
    periods.append(moire(s, "HOPG", "NiBr2")["period"])
plt.figure(figsize=(5, 3.2))
plt.plot(twists, np.array(periods) / 10)
plt.xlabel("twist HOPG − NiBr₂ (deg)")
plt.ylabel("longest moiré period (nm)")
plt.tight_layout()
plt.show()

# %%
fig, axs = plt.subplots(1, 3, figsize=(11, 3.8))
for ax, t in zip(axs, (0.0, 4.55, 9.0)):
    s = system.copy()
    s.layer("HOPG").angle = s.layer("NiBr2").angle + t
    sm = s.simulate(size=127.5, pixels=192)
    show_image(ax, sm.image, sm.extent)
    ax.set_title(f"twist {t:.2f}°: moiré {moire(s, 'HOPG', 'NiBr2')['period'] / 10:.2f} nm", fontsize=9)
plt.tight_layout()
plt.show()

# %% [markdown]
# To vary an angle **interactively** (slider, real time), use the GUI (section 10) or, in this notebook:
#
# ```python
# from mylattice import gui
# gui.notebook()
# gui.explore(system, size=127.5)        # parameters, static and dynamic views
# ```

# %% [markdown]
# ## 6. A measured image: peaks, hidden layers and the assignment of every peak
#
# `tutorials/data/sample_scan.txt` is a synthetic NiBr₂/HOPG topography with realistic STM artifacts (noise,
# scan-line offsets, quantization, scan drift), in the text format exported by Gwyddion. `analysis.load` reads it
# with its size; `find_peaks` lists the peaks that rise above the background of its FFT, and reads each of them as
# a first-order peak of a hexagonal lattice (lattice constant and angle).

# %%
image = analysis.load(os.path.join(HERE, "data", "sample_scan.txt"))
print(image)
peaks = analysis.find_peaks(image)
print(peaks.to_text(10, lattice_columns=True))

# %% [markdown]
# HOPG is invisible here: its peaks are too weak, and it shows up only through the moiré. `search_layer` finds its
# orientation by trying angles and counting how many measured peaks the model then explains.

# %%
model = Heterostructure([Layer.from_material("graphite", name="HOPG", angle=0.0, amplitude=0.5),
                         Layer.from_material("NiBr2", a=3.36, angle=6.7, amplitude=1.0),
                         Layer.stripe(26.1, angle=66.2, amplitude=0.1)],
                        order=3, beta=1.0, gamma=1.0, z=2.0, name="NiBr2 on HOPG")
candidates = analysis.search_layer(image, model, "HOPG")
for c in candidates[:3]:
    print(f"angle {c['angle']:6.2f}°: explains {c['explained']} of {c['total']} peaks")
model.layer("HOPG").angle = candidates[0]["angle"]

# %%
result = analysis.compare(image, model, out=None)
print(analysis.assignments_to_text(result["assignments"])[:2000])
plt.show()

# %% [markdown]
# ## 7. Raw STM files and their channels
#
# `mylattice.io.open_scan` reads a file once and lists its channels; `.image(channel)` returns one of them with its
# pixel size (y upward). Raw files keep their scan size, bias, setpoint and the scan rotation of the instrument
# (angles in mylattice are always in the frame of the image).
#
# ```python
# from mylattice.io import open_scan
# scan = open_scan("my_scan.sxm")                # Nanonis; Createc .dat works the same way
# print(scan.labels)                              # e.g. ['Z forward', 'Z backward', 'Current forward', ...]
# image = scan.image("Z forward", physical_units=True)    # heights in Angstrom
# print(image, image.meta["bias_mV"], image.meta.get("scan_rotation_deg"))
# ```
#
# Here with a small file written on the fly in the Nanonis format:

# %%
from mylattice.io import open_scan


def tiny_sxm(width_nm=5.0, n=32):
    z = sim.image[:n, :n]
    header = (f":SCAN_PIXELS:\n{n} {n}\n:SCAN_RANGE:\n{width_nm * 1e-9:e} {width_nm * 1e-9:e}\n:SCAN_DIR:\nup\n"
              ":BIAS:\n-1.75\n:SCAN_ANGLE:\n30\n:DATA_INFO:\n\tChannel\tName\tUnit\tDirection\tCalibration\tOffset\n"
              "\t14\tZ\tm\tboth\t1.0E+0\t0.0E+0\n\n:SCANIT_END:\n")
    data = np.concatenate([z.ravel(), z[:, ::-1].ravel()]).astype(">f4").tobytes()
    return header.encode() + b"\x1a\x04" + data


scan = open_scan(tiny_sxm(), filename="demo.sxm")
print(scan.labels, scan.meta)
print(scan.image("Z forward"))

# %% [markdown]
# ## 8. Machine-learning inference: network estimate and refinement
#
# A **network** is trained once for a system (lattice types and order) and a field of view, on synthetic images
# with realistic STM artifacts. It then estimates all parameters of a scan within seconds; a **refinement** against
# the image (the protocol of the paper, 1–2 minutes on a laptop) gives the most accurate values with calibrated
# 68 % intervals. The networks of the paper are distributed separately (see the README); this section is skipped if
# none is installed. Unpack them into `Documents/mylattice/networks` (found automatically), set the environment
# variable `MYLATTICE_NETWORKS` to the folder where you unpacked them, or add the folder in the GUI.

# %%
from mylattice.ml.networks import check, scan as scan_networks

networks = {n.name: n for n in scan_networks()}
print("networks found:", ", ".join(networks) or "none (see the README)")

# %% [markdown]
# The test image: a synthetic NiBr₂/HOPG scan with known parameters (`examples/paper/data/measurements`). First we
# check that the network fits it (field of view, pixel size) and our system (lattice types).

# %%
measured = analysis.load(os.path.join(REPO, "examples", "paper", "data", "measurements", "nibr2_hopg_synthetic.txt"))
net = networks.get("nibr2_hopg")
if net is not None:
    print(net.summary())
    print(check(net, image=measured, system=system))

# %%
if net is not None:
    import torch
    torch.set_num_threads(4)
    from mylattice.ml.api import infer_network, refine
    estimate = infer_network(measured, net)                    # network only: seconds
    print(estimate)
    print(estimate.table())

# %% [markdown]
# The refinement starts from the network estimate, which also serves as its prior. It runs 600 iterations by
# default (1–2 minutes); here 150 for speed. Compare with the true parameters of the synthetic image
# (`nibr2_hopg_synthetic_truth.yaml`): HOPG a = 2.418 Å, NiBr₂ a = 3.360 Å, twist −4.555°, β = 5.99, γ = 1.11,
# z = 4.07 Å.

# %%
if net is not None:
    refined = refine(estimate, iterations=60 if FAST else 150, twins=False)
    print(refined)
    print(refined.table())

# %%
if net is not None:
    a = refined.arrays
    fig, axs = plt.subplots(2, 2, figsize=(8.5, 8.5))
    dx = refined.grid.dx
    extent = (-a["experiment"].shape[1] * dx / 2, a["experiment"].shape[1] * dx / 2) * 2
    show_image(axs[0, 0], a["experiment"], extent)
    axs[0, 0].set_title("measurement (network region)", fontsize=9)
    show_image(axs[0, 1], a["model"], extent)
    axs[0, 1].set_title("reconstruction", fontsize=9)
    kmax = float(np.abs(a["kx"]).max())
    show_fft(axs[1, 0], a["log_power_experiment"], a["kx"], a["ky"], kmax)
    show_fft(axs[1, 1], a["log_power_model"], a["kx"], a["ky"], kmax)
    plt.tight_layout()
    plt.show()
    fitted = refined.system()                                  # the inferred model, ready to simulate
    print(fitted.summary())

# %% [markdown]
# `refined.save("folder")` writes the same files as the command line `mylattice-ml infer` (fit.json, report.json,
# a comparison figure, arrays and a Python script).

# %% [markdown]
# ## 9. Without a network: refining your own model
#
# When no trained network fits your system or field of view, refine your model directly: the starting values must
# be within a few percent (lattice constants) and a few degrees (angles), e.g. from section 6.
#
# ```python
# from mylattice.ml.api import refine_from_system
# fit = refine_from_system(image, model)          # 1-2 minutes; Laplace (lower-bound) uncertainties
# print(fit.table())
# ```
#
# or from the command line: `mylattice fit my_system.yaml scan.sxm --channel Z`.

# %% [markdown]
# ## 10. The interactive platform (GUI)
#
# Everything above (and the training of new networks on a computer cluster) is available with buttons in the web
# browser. In a terminal:
#
# ```bash
# mylattice-gui
# ```
#
# It opens a page with the three steps: **System** (layers from the database or custom, superstructures, scan),
# **Explore** (parameters by hand; static view and real-time angle) and **Inference** (load a scan, choose or train
# a network, run it, refine, compare). See `docs/gui.md`.
#
# **Next steps:** `docs/model.md` (the model and what can be determined), `docs/ml_inference.md` (networks:
# configuration, training, uncertainties), `examples/paper/` (the calculations of the paper).
