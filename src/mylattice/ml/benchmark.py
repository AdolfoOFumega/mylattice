"""Convergence benchmark of the refinement: perturbed starts on synthetic images of known parameters."""
import json
import math
import os
import time

import numpy as np
import torch

from .generator import SyntheticGenerator
from .params import exponential_factors
from .refine import FitVariables, Refiner


def perturb(params, gen, rel_a=0.02, angle=1.0, amp=1.5, dz=1.0):
    """Random start around the truth: a within +-rel_a, angles +-angle deg, amplitudes x/÷ amp, z +-dz."""
    p = {k: v.clone() for k, v in params.items()}
    L, N = p["a"].shape[1], p["s"].shape[1]
    u = lambda *shape: 2 * torch.rand(*shape, generator=gen, dtype=torch.float64) - 1   # noqa: E731
    p["a"] = p["a"] * (1 + rel_a * u(1, L))
    p["b"] = p["b"] * (1 + rel_a * u(1, L))
    p["alpha"] = p["alpha"] + angle * u(1, L)
    p["A"] = p["A"] * amp ** u(1, L)
    if "beta" in p:                                   # exponential coefficient law: s, c follow from beta, gamma
        p["beta"] = p["beta"] * amp ** u(1)
        p["gamma"] = p["gamma"] * amp ** u(1)
        p["s"], p["c"] = exponential_factors(p["beta"], p["gamma"], N)
    else:
        p["s"][:, 1:] = p["s"][:, 1:] * amp ** u(1, N - 1)
        p["c"][:, 1:] = p["c"][:, 1:] * amp ** u(1, N - 1)
    p["z"] = (p["z"] + dz * u(1)).clamp_min(0.0)
    p["frac"] = torch.zeros_like(p["frac"])
    p["drift"] = torch.zeros_like(p["drift"])
    return p


def refine_convergence(config, truth, n=50, iterations=400, strength=0.6, seed=0, out_dir=None,
                       tol_a=0.003, tol_angle=0.15, log=print):
    """
    Refine n synthetic images (truth with random registry, drift and artifacts) from perturbed starts.

    Converged: lattice constants of the non-stripe lattices within tol_a (relative) and their
    angles within tol_angle degrees. Returns a summary dict (also written to out_dir).
    """
    gen = SyntheticGenerator(config, "cpu")
    ps = gen.pspace
    rng = torch.Generator().manual_seed(seed)
    atomic = [l for l, lat in enumerate(config.system.lattices) if lat.lattice_type != "stripe"]
    rows = []
    t0 = time.time()
    for i in range(n):
        true = {k: v.clone() for k, v in truth.items()}
        sample = ps.sample(1, rng)
        true["frac"], true["drift"] = sample["frac"], sample["drift"] * 0.5
        with torch.no_grad():
            image, _ = gen.render(true, rng, strength=strength)
        refiner = Refiner(gen, image[0].double().numpy())
        variables = FitVariables(ps, perturb(true, rng))
        refiner.register(variables)
        refiner.fit(variables, iterations=iterations, log=lambda m: None)
        fit = {k: v.detach() for k, v in variables.physical().items()}
        da = (fit["a"][0] / true["a"][0] - 1).abs()
        dangle = torch.remainder(fit["alpha"][0] - true["alpha"][0] + 30, 60) - 30
        ok = bool((da[atomic] < tol_a).all() and (dangle[atomic].abs() < tol_angle).all())
        rows.append({"converged": ok, "da": da.tolist(), "dangle": dangle.tolist(),
                     "dz": float(fit["z"][0] - true["z"][0])})
        log(f"  {i + 1:3d}/{n}: {'ok ' if ok else 'BAD'} max |da/a| {float(da[atomic].max()):.4f}  "
            f"max |dangle| {float(dangle[atomic].abs().max()):.3f} deg  ({time.time() - t0:.0f} s)")
    rate = float(np.mean([r["converged"] for r in rows]))
    da = np.array([r["da"] for r in rows])
    dangle = np.array([r["dangle"] for r in rows])
    names = [lat.name for lat in config.system.lattices]
    summary = {"n": n, "iterations": iterations, "strength": strength, "convergence_rate": rate,
               "median_rel_err_a": dict(zip(names, np.median(da, axis=0).tolist())),
               "median_abs_err_angle_deg": dict(zip(names, np.median(np.abs(dangle), axis=0).tolist())),
               "median_abs_err_z": float(np.median([abs(r["dz"]) for r in rows])), "runs": rows}
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "refine_convergence.json"), "w") as f:
            json.dump(summary, f, indent=1)
    log(f"convergence rate {rate:.2f} over {n} perturbed starts")
    return summary


def synthetic_measurement(config, truth, seed=0, noise=None, strength=1.0, clean=False, drift_scale=1.0,
                          keep_registry=False):
    """
    A synthetic "measurement" of known parameters: random registry and drift, STM artifacts.

    noise : float, optional
        Fix the white-noise level (units of the clean-image std) instead of sampling it.
    keep_registry : bool
        Keep the registry (frac) and scan drift of `truth` instead of sampling them (e.g. to imitate the
        measurement a fit came from).
    Returns (image (n, n) array, true parameters with the sampled registry/drift, grid).
    """
    import copy
    gen = SyntheticGenerator(config, "cpu")
    ps = gen.pspace
    g = torch.Generator().manual_seed(int(seed))
    true = {k: v.clone() for k, v in truth.items()}
    sample = ps.sample(1, g)
    if not keep_registry:
        true["frac"] = sample["frac"]
        true["drift"] = sample["drift"] * drift_scale
    with torch.no_grad():
        if clean:
            image = gen.render_clean(true, out_dtype=torch.float64)[0]
        else:
            if noise is not None:
                spec = copy.deepcopy(config.artifacts)
                spec["white_noise"] = dict(spec.get("white_noise", {}), std=[float(noise), float(noise)])
                gen.artifacts.spec = spec
            image = gen.render(true, g, strength=strength)[0][0]
    return image.double().numpy(), true, gen.grid


def noise_sweep(config, checkpoints, truth, levels, n=200, refine_n=10, iterations=300, seed=0,
                device="cpu", out_dir=None, log=print):
    """
    Errors of the network (and of network + refinement) vs the white-noise level, at fixed true
    parameters with random registry and drift. Only white noise is added (other artifacts off),
    in units of the std of the clean image (SNR = 1 / noise).
    """
    from .infer import compare_with_truth, load_ensemble, predict_ensemble
    from .config import MLConfig
    ensemble = load_ensemble(checkpoints, device, log=log)
    raw = dict(config.raw)
    raw["artifacts"] = {"drift": (config.artifacts.get("drift") or {})}
    gen = SyntheticGenerator(MLConfig(raw, path=config.path), "cpu")
    ps = gen.pspace
    results = []
    for k, level in enumerate(levels):
        g = torch.Generator().manual_seed(int(seed) * 1000 + k)
        params = {key: value.repeat(n, *([1] * (value.dim() - 1))) for key, value in truth.items()}
        sample = ps.sample(n, g)
        params["frac"], params["drift"] = sample["frac"], sample["drift"]
        gen.artifacts.spec = {"white_noise": {"std": [float(level), float(level)]}}
        with torch.no_grad():
            images, _ = gen.render(params, g)
        decoded = predict_ensemble(ensemble, images)
        nn_rows = [compare_with_truth(ps, decoded["params"], {key: v[i:i + 1] for key, v in params.items()}, i)
                   for i in range(n)]
        refined_rows = []
        for i in range(min(refine_n, n)):
            refiner = Refiner(gen, images[i].double().numpy())
            start = {key: v[i:i + 1].clone() for key, v in decoded["params"].items()}
            variables = FitVariables(ps, start)
            refiner.register(variables)
            refiner.fit(variables, iterations=iterations, log=lambda m: None)
            fit = {key: v.detach() for key, v in variables.physical().items()}
            refined_rows.append(compare_with_truth(ps, fit, {key: v[i:i + 1] for key, v in params.items()}))
        entry = {"noise": float(level), "network": _median_errors(nn_rows), "refined": _median_errors(refined_rows)}
        results.append(entry)
        log(f"  noise {level:6.3f}: network " + ", ".join(f"{k} {v:.3g}" for k, v in entry["network"].items())
            + ("\n                 refined " + ", ".join(f"{k} {v:.3g}" for k, v in entry["refined"].items())
               if refined_rows else ""))
    summary = {"levels": [float(v) for v in levels], "n": n, "refine_n": refine_n, "results": results}
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "noise_sweep.json"), "w") as f:
            json.dump(summary, f, indent=1)
        plot_noise_sweep(summary, os.path.join(out_dir, "noise_sweep.png"))
    return summary


def _median_errors(rows):
    """Median absolute error of every parameter over a list of compare_with_truth rows."""
    if not rows:
        return {}
    out = {}
    for name in rows[0]:
        key = next(k for k in ("rel_err", "err_deg", "abs_err") if k in rows[0][name])
        values = [abs(r[name][key]) for r in rows if r[name][key] is not None]
        if values:
            out[name] = float(np.median(values))
    return out


def plot_noise_sweep(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    levels = summary["levels"]
    names = list(summary["results"][0]["network"])
    cols = 4
    rows = int(math.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 2.8 * rows), squeeze=False)
    for ax, name in zip(axes.flat, names):
        for kind, style in (("network", "o-"), ("refined", "s--")):
            values = [r[kind].get(name) for r in summary["results"]]
            if all(v is not None for v in values):
                ax.loglog(levels, values, style, label=kind)
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("noise / signal std")
    axes.flat[0].legend(fontsize=7)
    for ax in axes.flat[len(names):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
