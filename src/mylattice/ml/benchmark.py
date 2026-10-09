"""Convergence benchmark of the refinement: perturbed starts on synthetic images of known parameters."""
import json
import math
import os
import time

import numpy as np
import torch

from .generator import SyntheticGenerator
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
