"""
Benchmark of the inference protocol (network estimate + refinement) on synthetic test images of known parameters,
and calibration of the uncertainties of the refinement.

The refinement gives Laplace standard deviations that are lower bounds (white residual, exact model). Run on a few
hundred synthetic images of the system, `benchmark-refine` measures the actual errors of the protocol with the
same steps as `mylattice-ml infer` (network estimate, registry, moire twins, refinement with the network prior);
`calibrate-refine` turns them into one scale factor per parameter (68 % of the errors within the scaled Laplace
standard deviation) and writes them next to the network, where `infer` uses them for the 68 % intervals of its
report.

    mylattice-ml benchmark-refine CONFIG --start 0 --count 32 --out bench_000.npz     (bundles, e.g. on a cluster)
    mylattice-ml calibrate-refine bench_*.npz --out runs/<name>/refine_calibration.json
"""
import json
import math
import os
import time

import numpy as np
import torch

from .config import load_config
from .evaluate import SPLIT_SEEDS
from .generator import RECIPE_CHUNK, SyntheticGenerator
from .infer import predict_ensemble, screen_twins
from .reconstruct import image_metrics
from .refine import FitVariables, Refiner
from .train import load_model, run_dir


def recipe_subset(gen, recipe, start, count):
    """Images [start, start + count) of a recipe, identical to those of recipe_images (only the chunks needed
    are rendered). Returns (images (count, n, n) float64, params of the subset, artifact info of the subset)."""
    images, params, infos = [], [], []
    stop = min(start + count, recipe["n"])
    first, last = start // RECIPE_CHUNK, (stop - 1) // RECIPE_CHUNK
    for i, (sub, noisy, info) in enumerate(gen.recipe_batches(recipe)):
        if i < first:
            continue
        if i > last:
            break
        lo = max(start - i * RECIPE_CHUNK, 0)
        hi = min(stop - i * RECIPE_CHUNK, noisy.shape[0])
        images.append(noisy[lo:hi].to(torch.float64))
        params.append({k: v[lo:hi] for k, v in sub.items()})
        infos.append({k: v[lo:hi].cpu() for k, v in info.items()})
    params = {k: torch.cat([p[k] for p in params]) for k in params[0]}
    info = {k: torch.cat([d[k] for d in infos]) for k in infos[0]} if infos and infos[0] else {}
    return torch.cat(images), params, info


def _transformed(pspace, laplace, final):
    """Laplace standard deviations in the transformed units of the network outputs (log for log priors),
    scalars (S,) and angles (A,) in degrees; NaN where the refinement leaves a parameter unconstrained."""
    sd = {k: v.get("std") for k, v in laplace.items() if isinstance(v, dict)}
    values = pspace._scalar_values(final)[0]
    scal = []
    for j, (name, prior, _, _) in enumerate(pspace.scalars):
        s = sd.get(name)
        if s is None:
            scal.append(float("nan"))
        elif prior.is_log or laplace[name].get("unit") != "relative":
            scal.append(float(s))
        else:
            scal.append(float(s) * abs(float(values[j])))
    names = [lat.name for lat in pspace.system.lattices]
    ref = names[pspace.ref]
    ang = []
    for name, period, kind, l in pspace.angles:
        s_l, s_ref = sd.get(f"alpha.{names[l]}"), sd.get(f"alpha.{ref}")
        if s_l is None or (kind == "relative" and s_ref is None):
            ang.append(float("nan"))
        else:
            ang.append(math.hypot(s_l, s_ref) if kind == "relative" else float(s_l))
    return np.array(scal), np.array(ang)


def _errors(pspace, est, truth):
    """Errors of a parameter batch against the truth: scalars in transformed units (S), angles in degrees (A)."""
    e, t = pspace.encode(est), pspace.encode(truth)
    std = pspace.scalar_std.to(torch.float64)
    scal = ((e["scalar"].to(torch.float64) - t["scalar"].to(torch.float64)) * std).numpy()
    d = torch.remainder(e["angle"] - t["angle"] + math.pi, 2 * math.pi) - math.pi
    ang = (d * pspace.angle_periods() / (2 * math.pi)).numpy()
    return scal, ang


def benchmark_refinement(checkpoint, images_config=None, split="test", n_recipe=8192, start=0, count=32,
                         iterations=600, prior_weight=100.0, twins=True, out=None, log=print):
    """
    Network estimate + refinement (the steps of `infer`) on images [start, start + count) of a synthetic test set.

    The images are those of the `split` recipe (seed of the split, n_recipe samples) of `images_config` (default:
    the config of the network), e.g. the test set of a step-2 config to compare with its network on the same
    images. Writes `out` (npz): errors of the network and of the refinement, Laplace and network standard
    deviations, metrics and timing per image.
    """
    model, config, gen, state = load_model(checkpoint, "cpu")
    pspace = gen.pspace
    src = SyntheticGenerator(load_config(images_config), "cpu") if images_config else gen
    if src.grid.n != gen.grid.n or abs(src.grid.dx - gen.grid.dx) > 1e-9:
        raise ValueError("the test images and the network use different grids")
    recipe = src.make_recipe(n_recipe, SPLIT_SEEDS.get(split, 99))
    images, truth, info = recipe_subset(src, recipe, start, count)
    decoded = predict_ensemble([(model, config, gen, state)], images.float())
    n = images.shape[0]
    S, A = len(pspace.scalars), len(pspace.angles)
    rows = {k: np.full((n, S), np.nan) for k in ("err_net", "err_fit", "sd_net", "sd_fit")}
    rows.update({k: np.full((n, A), np.nan) for k in ("aerr_net", "aerr_fit", "asd_net", "asd_fit")})
    rows.update({k: np.full(n, np.nan) for k in ("corr_init", "corr_fit", "fftcorr_fit", "seconds", "n_candidates")})
    rows["failed"] = np.zeros(n, dtype=bool)
    rows["true_scalar"] = pspace._scalar_values({k: v.to(torch.float64) for k, v in truth.items()}).numpy()
    rows["true_angle"] = pspace._angle_values({k: v.to(torch.float64) for k, v in truth.items()}).numpy()
    for i in range(n):
        try:
            _benchmark_one(i, start, images, truth, decoded, pspace, gen, rows, iterations, prior_weight, twins, log)
        except Exception as err:                      # a failing image is recorded, the bundle continues
            rows["failed"][i] = True
            log(f"  image {start + i}: FAILED ({type(err).__name__}: {str(err).splitlines()[0][:120]})")
    if rows["failed"].any():
        log(f"{int(rows['failed'].sum())} of {n} images failed")
    return _finish(rows, start, n, pspace, info, checkpoint, config, images_config, split, n_recipe, iterations,
                   prior_weight, twins, out, log)


def _benchmark_one(i, start, images, truth, decoded, pspace, gen, rows, iterations, prior_weight, twins, log):
    """Network estimate + refinement of image i of the bundle; fills row i of `rows`."""
    t0 = time.time()
    quiet = lambda m: None  # noqa: E731
    truth_i = {k: v[i:i + 1].to(torch.float64) for k, v in truth.items()}
    init = {k: v[i:i + 1].clone() for k, v in decoded["params"].items()}
    prior = {k: tuple(x[i:i + 1] for x in v) for k, v in decoded["scalar"].items()}
    rows["err_net"][i], rows["aerr_net"][i] = (x[0] for x in _errors(pspace, init, truth_i))
    rows["sd_net"][i] = [float(prior[name][1][0]) for name in pspace.scalar_names]
    rows["asd_net"][i] = [float(decoded["angle"][name][1][i]) for name in pspace.angle_names]
    refiner = Refiner(gen, images[i].numpy())

    def start_vars(params):
        v = FitVariables(pspace, params)
        v.set_prior(prior, weight=prior_weight)
        return v

    variables = start_vars(init)
    refiner.register(variables)
    rows["corr_init"][i] = image_metrics(refiner, variables)["real_space_corr"]
    candidates = None
    if twins:
        variables, candidates = screen_twins(refiner, pspace, init, start_vars, "network", iterations, log=quiet)
    refiner.fit(variables, iterations=iterations, log=quiet)
    with torch.no_grad():
        final = {k: v.detach() for k, v in variables.physical().items()}
    laplace = refiner.laplace(variables)
    rows["err_fit"][i], rows["aerr_fit"][i] = (x[0] for x in _errors(pspace, final, truth_i))
    rows["sd_fit"][i], rows["asd_fit"][i] = _transformed(pspace, laplace, final)
    m = image_metrics(refiner, variables)
    rows["corr_fit"][i], rows["fftcorr_fit"][i] = m["real_space_corr"], m["log_fft_corr"]
    rows["n_candidates"][i] = len(candidates) if candidates else 1
    rows["seconds"][i] = time.time() - t0
    log(f"  image {start + i}: real-space corr {rows['corr_init'][i]:.3f} -> {rows['corr_fit'][i]:.3f}, "
        f"{rows['seconds'][i]:.0f} s")


def _finish(rows, start, n, pspace, info, checkpoint, config, images_config, split, n_recipe, iterations,
            prior_weight, twins, out, log):
    result = dict(rows, index=np.arange(start, start + n), scalar_names=np.array(pspace.scalar_names),
                  angle_names=np.array(pspace.angle_names), angle_periods=pspace.angle_periods().numpy(),
                  scalar_log=np.array([p.is_log for _, p, _, _ in pspace.scalars]),
                  white_noise=info.get("white_noise", torch.zeros(0)).numpy(),
                  meta=np.array(json.dumps({"checkpoint": os.path.abspath(checkpoint), "config": config.name,
                                            "images_config": images_config or config.name, "split": split,
                                            "n_recipe": n_recipe, "iterations": iterations,
                                            "prior_weight": prior_weight, "twins": twins})))
    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        np.savez_compressed(out, **result)
        log(f"wrote {out}")
    return result


def _median(err, is_log):
    err = err[np.isfinite(err)]
    if not err.size:
        return None
    return float(np.median(np.expm1(np.abs(err)))) if is_log else float(np.median(np.abs(err)))


def calibrate_refinement(bundles, out=None, log=print):
    """
    Combine benchmark bundles: median errors of the network and of the refinement, and the scale factor of the
    Laplace standard deviation of every parameter (68 % of the |error| / std below it), with the coverage of the
    scaled intervals checked on the other half of the images. Writes `out` (json) if given.
    """
    data = [np.load(b) for b in bundles]
    names = [str(x) for x in data[0]["scalar_names"]]
    anames = [str(x) for x in data[0]["angle_names"]]
    is_log = data[0]["scalar_log"]
    cat = {k: np.concatenate([d[k] for d in data]) for k in ("err_net", "err_fit", "sd_fit", "sd_net", "aerr_net",
                                                            "aerr_fit", "asd_fit", "corr_init", "corr_fit",
                                                            "seconds")}
    n = cat["err_fit"].shape[0]
    failed = int(sum(d["failed"].sum() for d in data if "failed" in d.files))
    report = {"n": int(n), "failed": failed, "bundles": [os.path.abspath(b) for b in bundles], "scale": {},
              "median_error": {},
              "coverage68_crossvalidated": {}, "unconstrained_fraction": {}}

    def entry(name, err_net, err_fit, sd, log_scale):
        ok = np.isfinite(err_fit) & np.isfinite(sd) & (sd > 0)
        report["unconstrained_fraction"][name] = float(1 - ok.mean())
        report["median_error"][name] = {"network": _median(err_net, log_scale), "refined": _median(err_fit, log_scale),
                                        "unit": "relative" if log_scale else ("deg" if name in anames else "abs")}
        if ok.sum() < 10:
            return
        z = np.abs(err_fit[ok] / sd[ok])
        report["scale"][name] = float(np.quantile(z, 0.6827))
        half = np.arange(z.size) % 2 == 0                  # factor from one half, coverage on the other
        f_a, f_b = np.quantile(z[half], 0.6827), np.quantile(z[~half], 0.6827)
        report["coverage68_crossvalidated"][name] = float(0.5 * ((z[~half] < f_a).mean() + (z[half] < f_b).mean()))

    for j, name in enumerate(names):
        entry(name, cat["err_net"][:, j], cat["err_fit"][:, j], cat["sd_fit"][:, j], bool(is_log[j]))
    for j, name in enumerate(anames):
        entry(name, cat["aerr_net"][:, j], cat["aerr_fit"][:, j], cat["asd_fit"][:, j], False)
    report["real_space_corr"] = {"network": float(np.nanmedian(cat["corr_init"])),
                                 "refined": float(np.nanmedian(cat["corr_fit"]))}
    report["seconds_per_image"] = {"median": float(np.nanmedian(cat["seconds"])),
                                   "max": float(np.nanmax(cat["seconds"]))}
    lines = [f"{n} images ({failed} failed); median real-space corr network {report['real_space_corr']['network']:.3f} -> refined "
             f"{report['real_space_corr']['refined']:.3f}; {report['seconds_per_image']['median']:.0f} s per image",
             f"  {'parameter':14s} {'network':>10s} {'refined':>10s} {'scale':>8s} {'cover68':>8s}"]
    for name, e in report["median_error"].items():
        fmt = (lambda v: "-" if v is None else (f"{100 * v:9.3g}%" if e["unit"] == "relative" else f"{v:10.3g}"))
        lines.append(f"  {name:14s} {fmt(e['network'])} {fmt(e['refined'])} "
                     f"{report['scale'].get(name, float('nan')):8.3g} "
                     f"{report['coverage68_crossvalidated'].get(name, float('nan')):8.2f}")
    log("\n".join(lines))
    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, "w") as f:
            json.dump(report, f, indent=1)
        log(f"wrote {out}")
    return report


def default_checkpoint(config_path):
    config = load_config(config_path)
    return os.path.join(run_dir(config), "best.pt")
