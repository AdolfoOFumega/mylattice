"""
In-memory inference of the model parameters of an STM image (for the GUI, notebooks and scripts; needs torch).

    from mylattice.io import open_scan
    from mylattice.ml.api import infer_network, refine

    image = open_scan("scan.sxm").image("Z forward")
    result = infer_network(image, "path/to/networks/snte_nbse2.yaml")      # network only: seconds
    print(result.table())                                                  # parameters with 68 % intervals
    refined = refine(result)                                               # + refinement: 1-2 minutes
    refined.save("my_inference")                                           # the files of `mylattice-ml infer`
    system = refined.system()                                              # a Heterostructure to simulate

`progress(fraction, message)` is called during the long steps and `cancel` (a threading.Event) stops them with
Cancelled; refining never changes the network result. The command line (`mylattice-ml infer`) gives the same
results and files.
"""
import json
import math
import os
import threading
from collections import OrderedDict

import numpy as np
import torch

from ..io import STMImage, crop_region, to_grid
from .infer import CALIBRATION_FILE, calibrated_intervals, predict_ensemble, screen_twins
from .preprocess import full_plane
from .reconstruct import (comparison_figure, experimental_peaks, export_script, image_metrics, model_arrays,
                          predicted_peaks, save_arrays)
from .refine import STAGES, FitVariables, Refiner

PERIODS = {"triangular": 60.0, "honeycomb": 60.0, "square": 90.0, "rectangular": 180.0, "stripe": 180.0}
QUANTITY = {"a": ("lattice constant a", "A"), "b": ("lattice constant b", "A"), "angle": ("orientation", "deg"),
            "twist": ("twist", "deg"), "A": ("amplitude", ""), "beta": ("nonlinearity beta", ""),
            "gamma": ("coupling gamma", ""), "z": ("vacuum decay z", "A"), "drift": ("scan drift", ""),
            "moire_a": ("moire period (lattice constant)", "A"), "moire": ("moire row spacing (FFT peak)", "A"),
            "ratio": ("lattice-constant ratio", ""), "a_cal": ("calibrated a", "A")}


class Cancelled(Exception):
    """Raised when a running inference or refinement is cancelled."""


# ---------------------------------------------------------------------------------------------- networks

class Network:
    """A trained network: model, its config and synthetic generator, and the refinement calibration (if any)."""

    def __init__(self, path, model, config, generator, state, calibration):
        self.path = path
        self.model = model
        self.config = config
        self.generator = generator
        self.state = state
        self.calibration = calibration

    @property
    def name(self):
        return self.config.name

    @property
    def pspace(self):
        return self.generator.pspace

    @property
    def grid(self):
        return self.generator.grid

    @property
    def field_of_view(self):
        """Width (Angstrom) of the region of an image that the network sees."""
        return float(self.grid.size)

    def __repr__(self):
        return (f"Network({self.name!r}, {self.grid.n} px x {self.grid.dx:.4f} A = {self.field_of_view:.1f} A, "
                f"step {self.state.get('step')}, calibration {'yes' if self.calibration else 'no'})")


_NETWORKS = OrderedDict()
_NETWORK_LOCK = threading.Lock()


def checkpoint_path(network):
    """best.pt of a network given as a NetworkInfo, a best.pt, its run folder or a released config (NAME.yaml)."""
    path = getattr(network, "checkpoint", None) or os.fspath(network)
    if os.path.isdir(path):
        path = os.path.join(path, "best.pt")
    elif path.lower().endswith((".yaml", ".yml")):
        from .config import load_config
        from .train import run_dir
        path = os.path.join(run_dir(load_config(path)), "best.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"no trained network at {path}")
    return path


def load_network(network, device="cpu"):
    """Load a trained network (kept in a small cache: loading again the same file is instantaneous)."""
    if isinstance(network, Network):
        return network
    from .train import load_model
    path = os.path.abspath(checkpoint_path(network))
    key = (path, os.path.getmtime(path), device)
    with _NETWORK_LOCK:
        if key in _NETWORKS:
            _NETWORKS.move_to_end(key)
            return _NETWORKS[key]
    model, config, generator, state = load_model(path, device)
    calibration = None
    cal_path = os.path.join(os.path.dirname(path), CALIBRATION_FILE)
    if os.path.exists(cal_path):
        with open(cal_path) as f:
            calibration = json.load(f)
        calibration["file"] = cal_path
    net = Network(path, model, config, generator, state, calibration)
    with _NETWORK_LOCK:
        _NETWORKS[key] = net
        while len(_NETWORKS) > 2:
            _NETWORKS.popitem(last=False)
    return net


# ---------------------------------------------------------------------------------------------- results

def _check(cancel):
    if cancel is not None and cancel.is_set():
        raise Cancelled("cancelled")


def _say(progress, fraction, message):
    if progress is not None:
        progress(float(min(max(fraction, 0.0), 1.0)), message)


def _float(x):
    return float(x.reshape(-1)[0]) if hasattr(x, "reshape") else float(x)


class InferenceResult:
    """
    Result of an inference (network estimate, refinement or fit from a system).

    Attributes
    ----------
    stage : 'network', 'refined' or 'fit'
    params : fitted parameters (the fit.json schema: lattices with a, b, angle, amplitude; beta, gamma, z, ...)
    estimates : list of rows {key, quantity, layer, value, low, high, std, unit, source, note} for every
        parameter, with its 68 % interval when known
    derived : twists, lattice-constant ratios, moire periods, calibrated lattice constants
    metrics : correlations of the reconstruction with the image (real space and log power spectra), peak metrics
    arrays : 'experiment', 'model', 'residual' (network grid, preprocessed), 'x' (Angstrom), 'log_power_experiment',
        'log_power_model', 'log_power_residual' (full k plane), 'kx', 'ky' (1/Angstrom)
    predicted_peaks : harmonics of the model {'q' (P, 2; half plane), 'amplitude', 'order', 'mask', 'label'}
    experimental_peaks : peaks of the measured power spectrum {'q', 'ratio'}
    report : the report of `mylattice-ml infer` (report.json)
    """

    def __init__(self, stage, network, image, grid, refiner, variables, init_params, decoded, report, center=None):
        self.stage = stage
        self.network = network
        self.image = image
        self.grid = grid
        self.center = center
        self.report = report
        self._refiner = refiner
        self._variables = variables
        self._init_params = init_params
        self._decoded = decoded
        self.pspace = refiner.gen.pspace
        with torch.no_grad():
            final = {k: v.detach() for k, v in variables.physical().items()}
        self._final = final
        self.params = self.pspace.to_dict(final)
        self.derived = {k: float(v[0]) for k, v in self.pspace.derived(final).items()}
        self.metrics = image_metrics(refiner, variables)
        report.update(fit=self.params, derived=self.derived, metrics=self.metrics)
        arrays = model_arrays(refiner, variables)
        fx = refiner.pre.fft
        log_exp, kx_full = full_plane(np.log(np.maximum(arrays["power_experiment"], 1e-30)), fx.kx)
        log_model, _ = full_plane(np.log(np.maximum(arrays["power_model"], 1e-30)), fx.kx)
        log_residual, _ = full_plane(np.log(np.maximum(arrays["power_residual"], 1e-30)), fx.kx)
        self.arrays = {"experiment": arrays["experiment"], "model": arrays["model"], "residual": arrays["residual"],
                       "x": refiner.grid.coords().numpy(), "log_power_experiment": log_exp,
                       "log_power_model": log_model, "log_power_residual": log_residual, "kx": kx_full, "ky": np.asarray(fx.ky)}
        peaks = predicted_peaks(refiner, variables)
        names = [lat.name for lat in self.pspace.system.lattices]
        peaks["label"] = [_peak_label(int(o), int(m), names) for o, m in zip(peaks["order"], peaks["mask"])]
        self.predicted_peaks = peaks
        self.experimental_peaks = experimental_peaks(refiner)
        self.estimates = []

    # .................................................................................... tables
    def _set_estimates(self, scalar_iv, angle_std, source):
        """scalar_iv: {name: (low, high)} (68 %), angle_std: {network angle name: std (deg)}."""
        system = self.pspace.system
        names = [lat.name for lat in system.lattices]
        ref = names[self.pspace.ref]
        rows = []

        def row(key, kind, layer, value, low=None, high=None, std=None, note=""):
            quantity, unit = QUANTITY[kind]
            if std is not None and low is None:
                low, high = value - std, value + std
            rows.append({"key": key, "quantity": quantity, "layer": layer, "value": value, "low": low, "high": high,
                         "std": std, "unit": unit, "source": source if (low is not None or std is not None) else "",
                         "note": note})

        for l, lat in enumerate(system.lattices):
            entry = self.params["lattices"][lat.name]
            tied = f"follows {lat.tie['to']}" if lat.tie is not None else ""
            for kind in ("a", "b"):
                if kind == "b" and lat.lattice_type != "rectangular":
                    continue
                prior = lat.a if kind == "a" else lat.b
                iv = scalar_iv.get(f"{kind}.{lat.name}")
                note = tied or ("fixed" if prior is not None and prior.is_fixed else "")
                row(f"{kind}.{lat.name}", kind, lat.name, entry[kind], *(iv or (None, None)), note=note)
            period = PERIODS.get(lat.lattice_type, 360.0)
            s_ref = angle_std.get(f"theta.{ref}")
            if lat.name == ref:
                std = s_ref
            else:
                s_rel = angle_std.get(f"dtheta.{lat.name}")
                std = None if s_rel is None else math.hypot(s_rel, s_ref or 0.0)
            row(f"angle.{lat.name}", "angle", lat.name, entry["angle"] % period, std=std,
                note=tied or ("modulo %g deg" % period))
            if lat.name != ref and f"twist.{lat.name}" in self.derived:
                row(f"twist.{lat.name}", "twist", lat.name, self.derived[f"twist.{lat.name}"],
                    std=angle_std.get(f"dtheta.{lat.name}"), note=f"relative to {ref}")
            iv = scalar_iv.get(f"A.{lat.name}")
            note = "reference (A = 1 by definition)" if lat.name == ref else ("fixed" if lat.amplitude.is_fixed else "")
            row(f"A.{lat.name}", "A", lat.name, entry["amplitude"], *(iv or (None, None)), note=note)
        for key in ("beta", "gamma"):
            if key in self.params:
                row(key, key, "", self.params[key], *(scalar_iv.get(key) or (None, None)))
        row("z", "z", "", self.params["z"], *(scalar_iv.get("z") or (None, None)))
        for key, value in self.derived.items():
            kind, _, layer = key.partition(".")
            if kind in ("moire_a", "moire", "ratio", "a_cal"):
                row(key, kind, layer, value, note="derived")
        self.estimates = rows

    def table(self):
        """Readable table of the estimates."""
        lines = [f"{'parameter':28s} {'value':>10s}  68 % interval            source"]
        for r in self.estimates:
            label = f"{r['quantity']} {r['layer']}".strip()
            interval = (f"[{r['low']:.5g}, {r['high']:.5g}]" if r["low"] is not None else "")
            unit = f" {r['unit']}" if r["unit"] else ""
            lines.append(f"{label:28s} {r['value']:10.5g}{unit:4s} {interval:22s} {r['source'] or r['note']}")
        return "\n".join(lines)

    # .................................................................................... outputs
    def system(self):
        """The fitted model as a Heterostructure (to simulate it, export it or explore it further)."""
        from ..heterostructure import Heterostructure
        system = Heterostructure.from_fit(self.params)
        system.name = (self.network.name if self.network else "fit") + f" ({self.stage})"
        return system

    def save(self, folder):
        """Write fit.json, report.json, comparison.png, arrays.npz and reconstruct_main.py (as the CLI)."""
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "fit.json"), "w") as f:
            json.dump(self.params, f, indent=1)
        with open(os.path.join(folder, "report.json"), "w") as f:
            json.dump(self.report, f, indent=1, default=float)
        comparison_figure(self._refiner, self._variables, os.path.join(folder, "comparison.png"),
                          title=f"{self.stage}: {self.network.name if self.network else 'fit'}")
        export_script(self.params, os.path.join(folder, "reconstruct_main.py"), self.grid,
                      source=self.image.meta.get("path", ""))
        save_arrays(self._refiner, self._variables, os.path.join(folder, "arrays.npz"))
        return folder

    def __repr__(self):
        m = self.metrics
        return (f"InferenceResult({self.stage}, real-space corr {m['real_space_corr']:.3f}, log-FFT corr "
                f"{m['log_fft_corr']:.3f})")


def _peak_label(order, mask, names):
    layers = [names[l] for l in range(len(names)) if mask >> l & 1]
    if order <= 1 and len(layers) == 1:
        return f"g1 {layers[0]}"
    kind = "cross" if len(layers) > 1 else "self"
    return f"g{order} {kind} ({', '.join(layers)})"


def _network_intervals(decoded):
    scalar_iv = {k: (_float(v[2]), _float(v[3])) for k, v in decoded["scalar"].items()
                 if v[2] is not None and v[3] is not None}
    angle_std = {k: _float(v[1]) for k, v in decoded["angle"].items()}
    return scalar_iv, angle_std


def _laplace_intervals(pspace, params, laplace):
    """68 % intervals from the Laplace standard deviations alone (lower bounds), in the names of the network."""
    names = [lat.name for lat in pspace.system.lattices]
    ref = names[pspace.ref]
    scalar_iv, angle_std = {}, {}
    for name, entry in laplace.items():
        if not isinstance(entry, dict) or entry.get("std") is None:
            continue
        s = entry["std"]
        kind, _, layer = name.partition(".")
        if kind in ("a", "b", "A") and layer in params["lattices"]:
            key = {"a": "a", "b": "b", "A": "amplitude"}[kind]
            value = params["lattices"][layer].get(key)
            if value:
                scalar_iv[name] = (value * math.exp(-s), value * math.exp(s))
        elif name in ("beta", "gamma") and name in params:
            scalar_iv[name] = (params[name] * math.exp(-s), params[name] * math.exp(s))
        elif name == "z":
            scalar_iv["z"] = (params["z"] - s, params["z"] + s)
    alpha = {k.split(".", 1)[1]: v.get("std") for k, v in laplace.items()
             if k.startswith("alpha.") and isinstance(v, dict) and v.get("std") is not None}
    if ref in alpha:
        angle_std[f"theta.{ref}"] = alpha[ref]
    for layer, s in alpha.items():
        if layer != ref:
            angle_std[f"dtheta.{layer}"] = math.hypot(s, alpha.get(ref, 0.0))
    return scalar_iv, angle_std


# ---------------------------------------------------------------------------------------------- inference

def _as_image(image, dx):
    if isinstance(image, STMImage):
        return image
    if dx is None:
        raise ValueError("give the pixel size dx (Angstrom) of the image array")
    return STMImage(np.asarray(image, dtype=float), dx)


def infer_network(image, network, dx=None, center=None, polish_registry=True, progress=None, cancel=None, log=None):
    """
    Network estimate of all parameters of an image (no refinement; seconds on a CPU).

    Parameters
    ----------
    image : STMImage, or a 2-D array with dx (Angstrom)
    network : Network, NetworkInfo, best.pt, its folder or a released config (NAME.yaml)
    center : (x, y) Angstrom from the image centre of the region of the network's field of view (default: centre)
    polish_registry : refine the translations of the lattices (real-space registry) after the Fourier phases
    progress, cancel : see the module docstring
    """
    log = log or (lambda m: None)
    image = _as_image(image, dx)
    _say(progress, 0.0, "loading the network")
    net = load_network(network)
    gen, pspace = net.generator, net.pspace
    exp = to_grid(image, gen.grid, center=center)
    _check(cancel)
    _say(progress, 0.05, "network prediction")
    decoded = predict_ensemble([(net.model, net.config, gen, net.state)], exp[None])
    refiner = Refiner(gen, exp)
    init = {k: v.detach().clone() for k, v in decoded["params"].items()}
    variables = FitVariables(pspace, init)
    variables.set_prior(decoded["scalar"], weight=100.0)
    _say(progress, 0.1, "registry from the Fourier phases")
    score = refiner.register(variables)
    _check(cancel)
    if polish_registry:
        def callback(stage, step, steps):
            _check(cancel)
            if step % 10 == 0 or step == steps:
                _say(progress, 0.15 + 0.8 * step / steps, f"registry in real space ({step}/{steps})")
        before, after = refiner.polish_registry(variables, callback=callback)
        log(f"  registry polished: real-space loss {before:.4f} -> {after:.4f}")
    report = {"image": {k: v for k, v in image.meta.items() if k != "scale_bar"}, "pixel_size_image": image.dx,
              "grid": {"pixels": gen.grid.n, "pixel_size": gen.grid.dx}, "network_path": net.path,
              "network": {"scalar": {k: {"value": _float(v[0]), "low68": _float(v[2]), "high68": _float(v[3])}
                                     for k, v in decoded["scalar"].items()},
                          "angle": {k: {"value": _float(v[0]), "std": _float(v[1])} for k, v in decoded["angle"].items()},
                          "aux": {k: _float(v) for k, v in decoded["aux"].items()}},
              "registry_score": score}
    if variables.prior_skipped:
        report["prior_skipped"] = list(variables.prior_skipped)
    if center is not None:
        report["center"] = [float(center[0]), float(center[1])]
    result = InferenceResult("network", net, image, gen.grid, refiner, variables, init, decoded, report, center)
    result._set_estimates(*_network_intervals(decoded), source="network")
    _say(progress, 1.0, "done")
    return result


def refine(result, iterations=600, twins=True, prior=True, prior_weight=100.0, progress=None, cancel=None, log=None):
    """
    Refine a network result against the image (the protocol of the paper; 1-2 minutes on a CPU).

    The network posterior is a prior on the amplitudes, beta, gamma and z (prior=False: none); the moire twins of the
    network solution are screened (twins=False: not); the 68 % intervals are calibrated when the network comes with
    refine_calibration.json, and are Laplace lower bounds otherwise. Returns a new InferenceResult.
    """
    log = log or (lambda m: None)
    if result._decoded is None:
        raise ValueError("refine() needs a network result (infer_network); a fit from a system is already refined")
    refiner, pspace, decoded = result._refiner, result.pspace, result._decoded
    weights = {s["name"]: s["steps"] for s in STAGES}
    total = sum(weights.values())

    def start(params):
        v = FitVariables(pspace, {k: x.clone() for k, x in params.items()})
        if prior:
            v.set_prior(decoded["scalar"], weight=prior_weight)
        return v

    def fit_callback(lo, hi):
        done = {}

        def callback(stage, step, steps):
            _check(cancel)
            if stage == "lbfgs":
                fraction = 0.92 + 0.08 * step / steps
            else:
                before = sum(weights[s["name"]] for s in STAGES[:[t["name"] for t in STAGES].index(stage)])
                fraction = (before + weights[stage] * step / steps) / total * 0.92
            if step % 10 == 0 or step == steps or done.get(stage) is None:
                done[stage] = step
                _say(progress, lo + (hi - lo) * fraction, f"refinement: {stage} ({step}/{steps})")
        return callback

    candidates = None
    if twins:
        _say(progress, 0.0, "screening the moire twins")
        screen_log = []

        def screen_callback(label, stage, step, steps):
            _check(cancel)
            if step == steps:
                _say(progress, 0.02 + 0.3 * min(len(screen_log) / 8.0, 1.0), f"candidate {label}: {stage}")
                screen_log.append(stage)
        variables, candidates = screen_twins(refiner, pspace, result._init_params, start, "network", iterations,
                                             log=log, callback=screen_callback)
        lo = 0.35
    else:
        variables = start(result._init_params)
        refiner.register(variables)
        lo = 0.0
    _check(cancel)
    refiner.fit(variables, iterations=iterations, log=log, callback=fit_callback(lo, 0.95))
    _say(progress, 0.96, "uncertainties (Laplace)")
    laplace = refiner.laplace(variables)
    report = dict(result.report)
    report.pop("refined", None)
    report["laplace_std"] = laplace
    if candidates:
        report["candidates"] = candidates
    out = InferenceResult("refined", result.network, result.image, result.grid, refiner, variables,
                          result._init_params, decoded, report, result.center)
    calibration = result.network.calibration if result.network else None
    if calibration and laplace:
        iv = calibrated_intervals(pspace, out._final, laplace, calibration)
        out.report["refined"] = dict(iv, calibration={"file": calibration.get("file"), "n_images": calibration.get("n")})
        scalar_iv = {k: (v["low68"], v["high68"]) for k, v in iv["scalar"].items()}
        angle_std = {k: v["std"] for k, v in iv["angle"].items()}
        out._set_estimates(scalar_iv, angle_std, source="refined (calibrated)")
    else:
        out._set_estimates(*_laplace_intervals(pspace, out.params, laplace), source="refined (Laplace, lower bound)")
    _say(progress, 1.0, "done")
    return out


def refine_from_system(image, system, dx=None, a_range=0.05, angle_range=3.0, fix_geometry=False, iterations=600,
                       pixels=None, progress=None, cancel=None, log=None, center=None, size=None):
    """
    Refine a Heterostructure (approximate lattice constants, angles, amplitudes) against an image without a network:
    for images that no trained network covers. The starting values must be close (a few percent, a few degrees).
    The 68 % intervals are Laplace lower bounds. The fit grid has `pixels` pixels (default: 256, or up to 512 when
    the first-order peaks need them; see mylattice.fitting.fit_pixels). center, size: fit only the square region of
    side `size` (Angstrom) around `center` ((x, y) Angstrom from the image centre); default: the whole image.
    """
    from ..fitting import ml_config, unresolved_layers
    from .config import MLConfig
    from .generator import SyntheticGenerator
    from .infer import reference_init
    log = log or (lambda m: None)
    image = _as_image(image, dx)
    if center is not None or size is not None:
        image = crop_region(image, center, size)
    _say(progress, 0.0, "setting up the fit")
    raw = ml_config(system, None, image=image, a_range=a_range, angle_range=angle_range, fix_geometry=fix_geometry,
                    pixels=pixels, name=system.name or "fit")
    config = MLConfig(raw)
    gen = SyntheticGenerator(config, "cpu")
    pspace = gen.pspace
    exp = to_grid(image, gen.grid)
    refiner = Refiner(gen, exp)
    init = reference_init(pspace, config)
    variables = FitVariables(pspace, init)
    refiner.register(variables)
    _check(cancel)
    weights = {s["name"]: s["steps"] for s in STAGES}
    total = sum(weights.values())

    def callback(stage, step, steps):
        _check(cancel)
        if step % 10 == 0 or step == steps:
            if stage == "lbfgs":
                fraction = 0.92 + 0.08 * step / steps
            else:
                before = sum(weights[s["name"]] for s in STAGES[:[t["name"] for t in STAGES].index(stage)])
                fraction = (before + weights[stage] * step / steps) / total * 0.92
            _say(progress, 0.02 + 0.93 * fraction, f"refinement: {stage} ({step}/{steps})")
    refiner.fit(variables, iterations=iterations, log=log, callback=callback)
    _say(progress, 0.96, "uncertainties (Laplace)")
    laplace = refiner.laplace(variables)
    report = {"image": {k: v for k, v in image.meta.items() if k != "scale_bar"}, "pixel_size_image": image.dx,
              "grid": {"pixels": gen.grid.n, "pixel_size": gen.grid.dx}, "start": system.to_dict(),
              "laplace_std": laplace}
    missing = unresolved_layers(system, gen.grid.dx)
    if missing:
        report["grid"]["unresolved"] = [{"layer": n, "g1": q} for n, q in missing]
    if center is not None:
        report["center"] = [float(center[0]), float(center[1])]
    out = InferenceResult("fit", None, image, gen.grid, refiner, variables, init, None, report, center)
    out._set_estimates(*_laplace_intervals(pspace, out.params, laplace), source="fit (Laplace, lower bound)")
    _say(progress, 1.0, "done")
    return out
