"""
Configuration of a network for a system (Heterostructure) and a field of view (no torch needed).

    from mylattice.ml.builder import training_config
    raw = training_config(system, image=my_image, steps=100000)     # dict; validated with MLConfig
    yaml.safe_dump(raw, open("my_network.yaml", "w"), sort_keys=False)

The priors are centred on the values of the system (lattice constants within +-rel_a, angles over the full
period unless angle_window is given, amplitudes within a factor amplitude_factor), with the STM artifact model of
the paper; the reference lattice (amplitude 1) is the strongest untied layer. The field of view is that of the image
(or size x size Angstrom), sampled with `pixels` pixels.
"""
import copy

import numpy as np

from ..heterostructure import ANGLE_PERIOD
from ..spectral import decay_constant
from .defaults import DEFAULT_ARTIFACTS, DEFAULT_TRAIN

PRESETS = {
    "standard": {"steps": 100000, "model": "base", "description": "the networks of the paper (several hours on a GPU)"},
    "quick": {"steps": 30000, "model": "small", "description": "a smaller network, about four times faster to train "
                                                              "and somewhat less accurate"},
    "pilot": {"steps": 5000, "model": "small", "description": "a test of the training chain (about 5 minutes on a "
                                                            "GPU; not accurate)"},
}


def _kmax(system, width, n):
    """Fourier range of the network: the first-order wavevectors of every lattice with a 25 % margin, within
    Nyquist (also for lattices too weak to show up in the image: they still shape it through cross terms)."""
    dx = width / n
    first = []
    for lattice in system.lattices():
        g = np.asarray(lattice.first_shell_neighbors, dtype=float).reshape(-1, 2)
        if len(g):
            first.append(float(np.hypot(g[:, 0], g[:, 1]).max()))
    longest = max(first) if first else np.pi / dx
    return float(min(0.95 * np.pi / dx, max(1.25 * longest, 1.0)))


def training_config(system, image=None, size=None, pixels=256, rel_a=0.10, angle_window=None, amplitude_factor=20.0,
                    beta=(0.05, 8.0), gamma=(0.05, 20.0), z=(0.0, 5.0), preset="standard", steps=None, name=None,
                    storage=None, calibration=None):
    """
    Network config (a dict) for `system` on the field of view of `image` (an STMImage) or of size x size Angstrom.

    Parameters
    ----------
    system : Heterostructure
        Layers, order and starting values; superstructures become tied lattices.
    image : STMImage, optional
        Measured image: the field of view is its central square (99.5 % of the shorter side).
    size : float, optional
        Field of view in Angstrom when no image is given.
    pixels : int
        Pixels per side of the network input (256 as in the paper).
    rel_a : float
        Relative half-width of the priors of the lattice constants (0.10 = +-10 %).
    angle_window : float, optional
        Half-width (degrees) of the priors of the angles around the system values; default: the full period.
    amplitude_factor : float
        Amplitudes within [A / factor, A * factor] of the (gauge-rescaled) system values.
    beta, gamma, z : (low, high)
        Ranges of the model parameters (log-uniform for beta and gamma).
    preset : 'standard', 'quick' or 'pilot' (see PRESETS); steps overrides its number of training steps.
    storage : dict, optional
        {'root': folder for runs and data sets, 'max_gb', 'max_files'} (e.g. on a cluster).
    calibration : dict, optional
        {'lattice': name, 'a': nominal a}: also report lattice constants calibrated with this lattice.
    """
    from .config import MLConfig
    if image is not None:
        ny, nx = image.data.shape
        width = 0.995 * min(nx, ny) * image.dx
        pixels = int(min(pixels, min(nx, ny)))
    elif size is not None:
        width = float(size)
    else:
        raise ValueError("give the image (STMImage) or the field of view size (Angstrom)")
    preset_info = PRESETS[preset]
    untied = [l for l in system.layers if l.tie is None]
    ref = max(untied, key=lambda l: l.amplitude)
    if ref.amplitude <= 0:
        raise ValueError("at least one layer needs a positive amplitude")
    scale = 1.0 / ref.amplitude                             # gauge: A_ref = 1 (beta -> beta / scale)
    lattices = []
    for layer in system.layers:
        a, b, angle = system.geometry(layer)
        entry = {"name": layer.name, "type": layer.lattice_type}
        if layer.material:
            entry["material"] = layer.material
        if layer.tie is not None:
            entry["tie"] = {"to": layer.tie["to"], "scale": float(layer.tie["scale"]),
                            "angle": float(layer.tie["rotation"])}
        else:
            entry["a"] = {"log_uniform": [float(a * (1 - rel_a)), float(a * (1 + rel_a))]}
            if layer.lattice_type == "rectangular":
                entry["b"] = {"log_uniform": [float(b * (1 - rel_a)), float(b * (1 + rel_a))]}
            period = ANGLE_PERIOD.get(layer.lattice_type, 360.0)
            if layer is ref:
                low, high = ((angle - angle_window, angle + angle_window) if angle_window else (0.0, period))
                entry["angle"] = {"uniform": [float(low), float(high)]}
            else:
                rel = angle - ref.angle
                if angle_window:
                    low, high = rel - angle_window, rel + angle_window
                else:
                    low, high = -period / 2, period / 2
                entry["angle"] = {"relative_to": ref.name, "uniform": [float(low), float(high)]}
        if layer is ref:
            entry["amplitude"] = {"fixed": 1.0}
        else:
            A = max(layer.amplitude * scale, 1e-3)
            entry["amplitude"] = {"log_uniform": [float(max(A / amplitude_factor, 1e-4)),
                                                  float(min(A * amplitude_factor, 50.0))]}
        lattices.append(entry)
    kmax = _kmax(system, width, pixels)
    train = copy.deepcopy(DEFAULT_TRAIN)
    train["steps"] = int(steps if steps is not None else preset_info["steps"])
    if train["steps"] < 20000:
        train["warmup_steps"] = max(100, train["steps"] // 10)
        train["loss"]["mse_warmup_steps"] = max(100, train["steps"] // 5)
        train["val"]["n"] = 512
        train["checkpoint_every"] = max(200, train["steps"] // 5)
    artifacts = copy.deepcopy(DEFAULT_ARTIFACTS)
    artifacts["strength_ramp"]["steps"] = min(artifacts["strength_ramp"]["steps"], max(1, train["steps"] // 4))
    raw = {
        "name": name or (system.name or "network").replace(" ", "_"), "seed": 1, "device": "auto",
        "system": {"order": system.order, "reference": ref.name, "lattices": lattices,
                   "coefficients": {"model": "exponential", "beta": {"log_uniform": [float(beta[0]), float(beta[1])]},
                                    "gamma": {"log_uniform": [float(gamma[0]), float(gamma[1])]}},
                   "transfer": {"kappa": float(decay_constant(system.work_function)),
                                "z": {"uniform": [float(z[0]), float(z[1])]}, "blur_sigma": {"fixed": 0.0}}},
        "image": {"pixels": int(pixels), "pixel_size": float(width / pixels), "fast_axis": "x", "bandlimit": True,
                  "preprocess": {"plane_order": 1, "line_level": "median", "clip_sigma": 5.0},
                  "fft": {"window": "circular", "alpha": 0.3, "pad": 1, "kmin": 0.1, "kmax": kmax}},
        "artifacts": artifacts, "model": {"preset": preset_info["model"], "dropout": 0.1}, "train": train,
        "output": None,
    }
    raw["output"] = f"runs/{raw['name']}"
    if calibration:
        raw["system"]["calibration"] = {"lattice": calibration["lattice"], "a": float(calibration["a"])}
    if storage:
        raw["storage"] = dict(storage)
    MLConfig(raw)                                           # validate
    return raw


def cost(raw):
    """Number of harmonic components of the network's forward model (training time grows with it)."""
    from .config import MLConfig
    return len(MLConfig(raw).system.structure().keys)
