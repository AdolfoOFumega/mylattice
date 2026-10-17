"""
Automatic fit of a model to a measured image (gradient refinement on the CPU; needs PyTorch).

Starting from your system file (approximate lattice constants, angles and amplitudes, e.g. read off the FFT), the
refinement adjusts the geometry, the amplitudes, beta, gamma, the vacuum decay z, the registry of the lattices and
the scan drift so that the model reproduces the image and its Fourier power. No neural network and no GPU are
needed; a run takes from a few seconds to a few minutes.

    mylattice fit my_system.yaml scan.sxm --channel Z --out my_fit        (command line)

    from mylattice.fitting import fit_image                             (Python)
    fitted = fit_image(Heterostructure.from_file("my_system.yaml"), "scan.sxm", out="my_fit", channel="Z")

The starting values must be close enough: within a few percent in the lattice constants and a few degrees in
the angles (set by a_range and angle_range). Check the starting point first with `mylattice compare`.

For unknown systems, very weak lattices or when the starting point is poor, use the two-step machine-learning
inference instead (docs/ml_inference.md).
"""
import json
import os

import numpy as np

from .analysis import load
from .heterostructure import Heterostructure
from .io import IMAGE_EXTENSIONS
from .spectral import decay_constant

FIT_PIXELS = 256          # usual resolution of the fit grid
MAX_FIT_PIXELS = 512      # finer grids when the first-order peaks need them (a fit step costs ~ pixels^2)


def first_order_q(system):
    """{layer name: largest first-order wavevector |g1| (1/Angstrom)} of the layers of a system."""
    out = {}
    for layer, lattice in zip(system.layers, system.lattices()):
        g = np.asarray(lattice.first_shell_neighbors, dtype=float).reshape(-1, 2)
        out[layer.name] = float(np.hypot(g[:, 0], g[:, 1]).max()) if len(g) else 0.0
    return out


def fit_pixels(system, width, available, pixels=None):
    """
    Pixels of the fit grid over `width` Angstrom: `pixels` if given; otherwise 256, or more (up to 512, and at most
    the `available` pixels of the image) when the first-order peaks of the system need a finer grid, so that the
    Fourier range of the fit (0.95 of the Nyquist wavevector pi / dx) covers 1.3 |g1|.
    """
    if pixels is not None:
        return int(min(pixels, available))
    longest = max(first_order_q(system).values(), default=0.0)
    need = int(np.ceil(width * 1.3 * longest / (0.95 * np.pi)))
    return int(min(available, max(FIT_PIXELS, min(need, MAX_FIT_PIXELS))))


def unresolved_layers(system, dx):
    """[(layer name, |g1|)] of the layers whose first-order peaks lie beyond the Fourier range of a grid of pixel
    size dx (0.95 pi / dx): the fit sees them only through the moire and the other harmonics."""
    limit = 0.95 * np.pi / dx
    return [(name, q) for name, q in first_order_q(system).items() if q > limit]


def ml_config(system, image_path, size=None, channel=0, colormap="luminance", origin="upper", scale_bar=None,
              a_range=0.05, angle_range=3.0, fix_geometry=False, pixels=None, name="fit", image=None):
    """
    Configuration of mylattice.ml for refining `system` against an image (a dict; see docs/ml_inference.md).

    The amplitude of the strongest untied layer is the reference (A = 1; beta rescaled accordingly, which leaves
    the image unchanged). Priors: lattice constants within +-a_range (relative), angles within +-angle_range
    degrees of the system file (or fixed with fix_geometry), amplitudes within a factor 30, beta, gamma and z free.
    `image` (an STMImage already loaded) replaces reading `image_path`. The fit grid covers the image with `pixels`
    pixels (default: see fit_pixels, enough for the first-order peaks).
    """
    from .ml.defaults import DEFAULT_ARTIFACTS, DEFAULT_TRAIN
    if image is None:
        image = load(image_path, size=size, channel=channel, scale_bar=scale_bar, colormap=colormap, origin=origin)
    image_path = image_path or image.meta.get("path", "image.npz")
    ny, nx = image.data.shape
    width = min(nx, ny) * image.dx * 0.995                       # grid inside the image
    n = fit_pixels(system, width, min(nx, ny), pixels)
    dx = width / n
    rendered = os.path.splitext(image_path)[1].lower() in IMAGE_EXTENSIONS
    untied = [l for l in system.layers if l.tie is None]
    ref = max(untied, key=lambda l: l.amplitude)
    if ref.amplitude <= 0:
        raise ValueError("at least one layer needs a positive amplitude")
    scale = 1.0 / ref.amplitude                                    # gauge: A_ref = 1, beta -> beta / scale
    lattices, reference_fit = [], {}
    for layer in system.layers:
        a, b, angle = system.geometry(layer)
        A = layer.amplitude * scale
        entry = {"name": layer.name}
        if layer.tie is not None:
            entry["tie"] = {"to": layer.tie["to"], "scale": layer.tie["scale"], "angle": layer.tie["rotation"]}
            entry["type"] = layer.lattice_type
        else:
            entry["type"] = layer.lattice_type
            if fix_geometry:
                entry["a"] = {"fixed": a}
            else:
                entry["a"] = {"log_uniform": [a * (1 - a_range), a * (1 + a_range)]}
            if layer.lattice_type == "rectangular":
                entry["b"] = {"fixed": b} if fix_geometry else {"log_uniform": [b * (1 - a_range), b * (1 + a_range)]}
            d = 1e-6 if fix_geometry else angle_range
            if layer is ref:
                entry["angle"] = {"uniform": [angle - d, angle + d]}
            else:
                rel = angle - ref.angle
                entry["angle"] = {"relative_to": ref.name, "uniform": [rel - d, rel + d]}
        if layer is ref:
            entry["amplitude"] = {"fixed": 1.0}
        else:
            A0 = max(A, 1e-3)
            entry["amplitude"] = {"log_uniform": [A0 / 30.0, A0 * 30.0]}
        lattices.append(entry)
        reference_fit[layer.name] = {"type": layer.lattice_type, "a": a, "angle": angle, "amplitude": A}
        if layer.lattice_type == "rectangular":
            reference_fit[layer.name]["b"] = b
    # Fourier range of the fit: the first-order peaks of the model, within Nyquist
    sim = system.simulate(size=width, pixels=n)
    table = sim.harmonics(min_amplitude=1e-4)
    first = [r["q"] for r in table if r["order"] == 1] or [r["q"] for r in table]
    kmax = float(min(0.95 * np.pi / dx, 1.3 * max(first)))
    strong = [r["q"] for r in table if r["amplitude"] > 0.01]
    kmin = float(max(2.5 * 2 * np.pi / width, min(0.1, 0.5 * min(strong)))) if strong else 0.1
    beta = system.beta / scale
    experiment = {"path": os.path.abspath(image_path), "origin": origin, "channel": channel}
    if size is not None:
        experiment["scan_size"] = float(size)
    elif image_path.lower().endswith((".npy", ".txt", ".asc", ".csv")) or (rendered and scale_bar is None):
        experiment["scan_size"] = nx * image.dx
    if rendered:
        experiment["colormap"] = colormap
        if scale_bar is not None:
            experiment["scale_bar"] = {"length_A": float(scale_bar)}
    raw = {
        "name": name, "seed": 1, "device": "cpu",
        "system": {"order": system.order, "reference": ref.name, "lattices": lattices,
                   "coefficients": {"model": "exponential", "beta": {"log_uniform": [0.02, 30.0]},
                                    "gamma": {"log_uniform": [0.02, 50.0]}},
                   "transfer": {"kappa": float(decay_constant(system.work_function)), "z": {"uniform": [0.0, 8.0]},
                                "blur_sigma": {"fixed": 0.0}}},
        "image": {"pixels": n, "pixel_size": dx, "fast_axis": "x",
                  "bandlimit": bool(rendered or n < min(nx, ny)),
                  "preprocess": {"plane_order": 1, "line_level": "median", "clip_sigma": 5.0},
                  "fft": {"window": "circular", "alpha": 0.3, "pad": 1, "kmin": kmin, "kmax": kmax}},
        "artifacts": DEFAULT_ARTIFACTS, "model": {"preset": "small"}, "train": DEFAULT_TRAIN,
        "experiment": experiment,
        "reference_fit": {"lattices": reference_fit, "coefficient_model": "exponential",
                          "cross_weights": "multinomial", "beta": float(np.clip(beta, 0.03, 25.0)),
                          "gamma": float(np.clip(system.gamma, 0.03, 40.0)), "z": float(np.clip(system.z, 0, 7.9))},
        "output": f"runs/{name}",
    }
    return raw


def fit_image(system, image_path, out="fit", size=None, channel=0, colormap="luminance", origin="upper",
              scale_bar=None, a_range=0.05, angle_range=3.0, fix_geometry=False, iterations=600, pixels=None,
              verbose=True):
    """
    Refine `system` against a measured image and write the results to `out`:

        fitted_system.yaml     the refined parameters (a system file: simulate, compare, fit again)
        comparison.png         measurement and fitted model, with the harmonics identified in the FFT
        assignment.csv         every measured Fourier peak with its order and origin
        fit.json, report.json  full result of the refinement (metrics, Laplace uncertainties and correlations; the
                               uncertainties are lower bounds: they ignore model errors and correlated noise)
        refine.log             log of the refinement
        refine_config.yaml     the configuration used (can be run with `mylattice-ml refine`)

    Returns the fitted Heterostructure.
    """
    try:
        import torch  # noqa: F401
    except ImportError as err:
        raise ImportError("`fit` needs PyTorch: in the mylattice folder run  pip install \".[ml]\"  (`simulate`, "
                          "`peaks`, `search` and `compare` do not need it)") from err
    import yaml
    from .analysis import compare
    from .ml.cli import main as ml_main
    os.makedirs(out, exist_ok=True)
    raw = ml_config(system, image_path, size=size, channel=channel, colormap=colormap, origin=origin,
                    scale_bar=scale_bar, a_range=a_range, angle_range=angle_range, fix_geometry=fix_geometry,
                    pixels=pixels, name=os.path.basename(os.path.abspath(out)) or "fit")
    cfg = os.path.join(out, "refine_config.yaml")
    with open(cfg, "w") as f:
        f.write("# Written by mylattice fit (mylattice.fitting.ml_config)\n")
        yaml.safe_dump(raw, f, sort_keys=False, default_flow_style=None)
    import contextlib
    log_path = os.path.join(out, "refine.log")
    if verbose:
        print(f"refining (about a minute; details in {log_path}) ...")
    with open(log_path, "w") as log, contextlib.redirect_stdout(log):
        ml_main(["refine", cfg, "--image", os.path.abspath(image_path), "--init", "reference", "--out", out,
                 "--iterations", str(int(iterations))])
    with open(os.path.join(out, "fit.json")) as f:
        fitted = Heterostructure.from_fit(json.load(f))
    fitted.name = (system.name + " (fitted)").strip()
    fitted.work_function = system.work_function
    fitted.save(os.path.join(out, "fitted_system.yaml"))
    image = load(image_path, size=size, channel=channel, scale_bar=scale_bar, colormap=colormap, origin=origin)
    compare(image, fitted, out=out, title=fitted.name)
    if verbose:
        report = json.load(open(os.path.join(out, "report.json")))
        m = report.get("metrics", {})
        print(fitted.summary())
        if m:
            print(f"agreement: real-space correlation {m.get('real_space_corr', float('nan')):.3f}, "
                  f"log-FFT correlation {m.get('log_fft_corr', float('nan')):.3f}")
        print(f"results in {out}/: fitted_system.yaml (the refined model), comparison.png, assignment.csv; "
              f"fit.json and report.json hold the full result (report.json uncertainties are lower bounds)")
    return fitted
