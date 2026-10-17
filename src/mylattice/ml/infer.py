"""Inference on an experimental image: NN estimate (or manual fit) -> registry -> refinement -> report."""
import json
import math
import os

import numpy as np
import torch

from .config import load_config
from .generator import SyntheticGenerator
from .io import experiment_image, to_grid
from .reconstruct import comparison_figure, export_script, image_metrics, save_arrays
from .refine import FitVariables, Refiner


def load_ensemble(checkpoints, device="cpu", log=print):
    """[(model, config, generator, state)] of one or more checkpoints (same config)."""
    from .train import load_model
    ensemble = []
    for path in checkpoints:
        ensemble.append(load_model(path, device))
        log(f"  network {path}: step {ensemble[-1][3].get('step')}")
    return ensemble


def predict_ensemble(ensemble, images, batch_size=64):
    """
    Decoded predictions (mixture of the members, calibrated) for images (N, n, n) on the training grid.
    """
    from .evaluate import apply_calibration
    from .train import amp_dtype_for, predict
    outs = []
    for model, config, gen, state in ensemble:
        out = predict(model, gen, torch.as_tensor(images, dtype=torch.float32), batch_size=batch_size,
                      amp_dtype=amp_dtype_for(gen.device))
        outs.append(apply_calibration(out, state.get("calibration")))
    pspace = ensemble[0][2].pspace
    mu = torch.stack([o["mu"] for o in outs])
    var = torch.stack([torch.exp(o["logvar"]) for o in outs]).mean(0) + mu.var(0, unbiased=False)
    unit = torch.stack([o["angle"] / o["angle"].norm(dim=-1, keepdim=True) for o in outs])
    resultant = unit.mean(0)
    R = resultant.norm(dim=-1).clamp(1e-6, 1.0)
    kappa = 1.0 / (torch.stack([1.0 / o["kappa"] for o in outs]).mean(0) + 2 * (1 - R))
    aux = torch.stack([o["aux_mu"] for o in outs]).mean(0)
    return pspace.decode(mu.mean(0), torch.log(var), resultant, kappa, aux)


def network_estimate(checkpoints, stm_image, log=print):
    """Ensemble prediction for one STMImage, resampled to the training grid."""
    ensemble = load_ensemble(checkpoints, "cpu", log=log)
    image = to_grid(stm_image, ensemble[0][2].grid)
    return predict_ensemble(ensemble, image[None])


def compare_with_truth(pspace, params, truth, i=0):
    """Errors of a parameter set against the truth: relative (a, A, s, c), degrees (angles), Angstrom (z)."""
    rows = {}
    ref = pspace.ref
    for l, lat in enumerate(pspace.system.lattices):
        t, f = float(truth["a"][0, l]), float(params["a"][i, l])
        rows[f"a.{lat.name}"] = {"true": t, "fit": f, "rel_err": f / t - 1}
        t, f = float(truth["alpha"][0, l]), float(params["alpha"][i, l])
        err = (f - t + 0.5 * lat.period) % lat.period - 0.5 * lat.period
        rows[f"angle.{lat.name}"] = {"true": t, "fit": t + err, "err_deg": err}
        if l != ref:
            t, f = float(truth["A"][0, l]), float(params["A"][i, l])
            rows[f"A.{lat.name}"] = {"true": t, "fit": f, "rel_err": f / t - 1}
            twist_t = float(truth["alpha"][0, l] - truth["alpha"][0, ref])
            twist_f = float(params["alpha"][i, l] - params["alpha"][i, ref])
            err = (twist_f - twist_t + 0.5 * lat.period) % lat.period - 0.5 * lat.period
            rows[f"twist.{lat.name}"] = {"true": twist_t, "fit": twist_t + err, "err_deg": err}
    for key in ("beta", "gamma"):
        if key in truth and key in params:
            t, f = float(truth[key][0]), float(params[key][i])
            rows[key] = {"true": t, "fit": f, "rel_err": f / t - 1 if t else None}
    for n in range(2, pspace.N + 1):
        for key in ("s", "c"):
            t, f = float(truth[key][0, n - 1]), float(params[key][i, n - 1])
            rows[f"{key}{n}"] = {"true": t, "fit": f, "rel_err": f / t - 1 if t else None}
    t, f = float(truth["z"][0]), float(params["z"][i])
    rows["z"] = {"true": t, "fit": f, "abs_err": f - t}
    return rows


def format_comparison(rows):
    lines = [f"  {'parameter':12s} {'true':>10s} {'fit':>10s}   error"]
    for name, r in rows.items():
        if "rel_err" in r:
            err = "-" if r["rel_err"] is None else f"{100 * r['rel_err']:+.3f} %"
        elif "err_deg" in r:
            err = f"{r['err_deg']:+.4f} deg"
        else:
            err = f"{r['abs_err']:+.4f} A"
        lines.append(f"  {name:12s} {r['true']:10.5g} {r['fit']:10.5g}   {err}")
    return "\n".join(lines)


def reference_init(pspace, config):
    """Manual fit as initial parameters; its Gaussian blur becomes an effective vacuum decay."""
    params = pspace.from_dict(config.reference_fit)
    blur = float(params["blur"][0])
    if blur > 0 and pspace.system.blur.is_fixed:
        # exp(-sigma^2 q^2 / 2) ~ exp(-z q^2 g(q)) with g ~ 0.2 / A over the observed q range
        params["z"] = params["z"] + 2.4 * blur ** 2
        params["blur"] = torch.zeros_like(params["blur"])
    return params


# candidate solutions count as equally good when their misfit (the larger of the unexplained real-space variance
# 1 - r^2 and of 1 - r_fft for the log power spectra, each relative to the best candidate) is within this fraction
# of the best (about the scatter of a short refinement on noisy images; strict on clean ones)
SCREEN_TOLERANCE = 0.05


def screen_twins(refiner, pspace, init, start, source, iterations, log=print, callback=None):
    """
    Refine the initial parameters and their moire twins briefly and choose among them.

    Equally good fits are possible (moire partner ambiguity). The source is refined first and the twins are built
    from its refined parameters, so that they differ from it only in the ambiguous lattice and keep the harmonics
    actually seen in the image; every twin is refined briefly. The misfit of a candidate is the larger of its
    unexplained real-space variance 1 - r^2 and of 1 - r_fft (correlation of the log power spectra), each relative
    to the best value among the candidates: the real space is sensitive to the registry of the moire pattern, the
    power spectrum to the positions of weak Bragg peaks, which distinguish twins that give the same moire harmonics.
    The candidates within SCREEN_TOLERANCE of the smallest misfit are kept, and among them the most plausible under
    the priors is chosen, then the source (the network estimate), then the one closest to the centres of the priors.
    `start(params)` builds the FitVariables (with the network prior, if any).
    Returns (variables of the chosen candidate, report of the candidates or None if there were no twins).
    """
    def screen(label, params, iters):
        v = start(params)
        refiner.register(v)
        stage_cb = None if callback is None else (lambda stage, step, steps: callback(label, stage, step, steps))
        refiner.fit(v, iterations=iters, lbfgs_steps=2, log=lambda m: None, callback=stage_cb)
        m = image_metrics(refiner, v)
        phys = {k: x.detach() for k, x in v.physical().items()}
        log(f"  candidate {label}: real-space corr {m['real_space_corr']:.3f}, "
            f"prior violation {pspace.prior_violation(phys):.3f}")
        return {"label": label, "variables": v, "real_space_corr": m["real_space_corr"],
                "log_fft_corr": m["log_fft_corr"], "prior_violation": pspace.prior_violation(phys),
                "lattice_offcentre": pspace.lattice_offcentre(phys),
                "lattices": {lat.name: {"a": float(phys["a"][0, l]), "angle": float(phys["alpha"][0, l])}
                             for l, lat in enumerate(pspace.system.lattices)}}

    screened = [screen(source, init, iterations)]
    refined_source = {k: x.detach().clone() for k, x in screened[0]["variables"].physical().items()}
    screened += [screen(label, params, min(iterations, 300)) for label, params in pspace.moire_twins(refined_source)]
    if len(screened) == 1:
        return screened[0]["variables"], None
    real = min(1 - c["real_space_corr"] ** 2 for c in screened)
    fft = min(1 - c["log_fft_corr"] for c in screened)
    for c in screened:
        c["misfit"] = max((1 - c["real_space_corr"] ** 2) / max(real, 1e-12), (1 - c["log_fft_corr"]) / max(fft, 1e-12))
    best = min(c["misfit"] for c in screened)
    equivalent = [c for c in screened if c["misfit"] <= (1 + SCREEN_TOLERANCE) * best]
    chosen = min(equivalent, key=lambda c: (round(c["prior_violation"], 3), c is not screened[0],
                                            c["lattice_offcentre"], -c["real_space_corr"]))
    log(f"  chosen: {chosen['label']} ({len(equivalent)} candidate(s) with a misfit within "
        f"{100 * SCREEN_TOLERANCE:.0f} % of the best)")
    return chosen["variables"], [{k: v for k, v in c.items() if k != "variables"} | {"chosen": c is chosen}
                                 for c in screened]


CALIBRATION_FILE = "refine_calibration.json"


def calibrated_intervals(pspace, final, laplace, calibration):
    """
    68 % intervals of the refined parameters: the Laplace standard deviations scaled by the factors measured on
    synthetic test images (`mylattice-ml calibrate-refine`), in the names of the network outputs.
    Returns {name: {"value", "low68", "high68"}} for scalars and {name: {"value", "std"}} (degrees) for angles.
    """
    scale = calibration.get("scale", {})
    sd = {k: v.get("std") for k, v in laplace.items() if isinstance(v, dict)}
    names = [lat.name for lat in pspace.system.lattices]
    ref = names[pspace.ref]
    scalar_values = pspace._scalar_values(final)[0]
    out = {"scalar": {}, "angle": {}}
    for j, (name, prior, _, _) in enumerate(pspace.scalars):
        s, f = sd.get(name), scale.get(name)
        if s is None or f is None:
            continue
        t = float(scalar_values[j])
        if prior.is_log:                                   # Laplace std of a log variable: relative
            value, half = math.exp(t), f * s
            out["scalar"][name] = {"value": value, "low68": value * math.exp(-half), "high68": value * math.exp(half)}
        else:
            half = f * s * (abs(t) if laplace[name].get("unit") == "relative" else 1.0)
            out["scalar"][name] = {"value": t, "low68": t - half, "high68": t + half}
    angle_values = pspace._angle_values(final)[0]
    for j, (name, period, kind, l) in enumerate(pspace.angles):
        f = scale.get(name)
        s_l, s_ref = sd.get(f"alpha.{names[l]}"), sd.get(f"alpha.{ref}")
        if f is None or s_l is None or (kind == "relative" and s_ref is None):
            continue
        s = math.hypot(s_l, s_ref) if kind == "relative" else s_l
        value = float(angle_values[j])
        out["angle"][name] = {"value": value if value <= period / 2 else value - period, "std": f * s}
    return out


def run_inference(args, use_network=True, log=print):
    config = load_config(args.config)
    gen = SyntheticGenerator(config, "cpu")
    pspace = gen.pspace
    image = experiment_image(config, args.image, scan_size=getattr(args, "scan_size", None), log=log)
    exp = to_grid(image, gen.grid)
    os.makedirs(args.out, exist_ok=True)
    truth = None
    if getattr(args, "truth", None):
        with open(args.truth) as f:
            truth = pspace.from_dict(json.load(f))
    report = {"image": {k: v for k, v in image.meta.items() if k != "scale_bar"},
              "pixel_size_image": image.dx, "grid": {"pixels": gen.grid.n, "pixel_size": gen.grid.dx}}
    log(f"{image} -> {gen.grid} ({gen.grid.size:.1f} A)")

    if use_network:
        from .train import run_dir
        checkpoints = args.checkpoint or [os.path.join(run_dir(config), "best.pt")]
        for path in checkpoints:
            if not os.path.exists(path):
                raise FileNotFoundError(f"no trained network at {path}: train it first with `mylattice-ml train "
                                        f"{args.config}` (or give --checkpoint)")
        decoded = network_estimate(checkpoints, image, log=log)
        init = decoded["params"]
        if getattr(args, "init", "reference") not in (None, "reference"):
            # start from a given fit (e.g. an alternative model hypothesis), with the prior of the network
            with open(args.init) as f:
                init = pspace.from_dict(json.load(f))
        report["network"] = {
            "scalar": {k: {"value": float(v[0][0]), "low68": float(v[2][0]), "high68": float(v[3][0])}
                       for k, v in decoded["scalar"].items()},
            "angle": {k: {"value": float(v[0][0]), "std": float(v[1][0])} for k, v in decoded["angle"].items()},
            "aux": {k: float(v[0]) for k, v in decoded["aux"].items()}}
        source = "network" if getattr(args, "init", "reference") in (None, "reference") else args.init
        if truth is not None:
            report["truth_comparison_network"] = compare_with_truth(pspace, init, truth)
            log("network estimate vs truth:\n" + format_comparison(report["truth_comparison_network"]))
    elif args.init == "reference":
        init = reference_init(pspace, config)
        source = "reference fit"
    else:
        with open(args.init) as f:
            init = pspace.from_dict(json.load(f))
        source = args.init
    log(f"initial parameters from the {source}")

    refiner = Refiner(gen, exp)
    scalar_prior = decoded["scalar"] if (use_network and not getattr(args, "no_prior", False)) else None

    def start(params):
        variables = FitVariables(pspace, params)
        if scalar_prior is not None:
            variables.set_prior(scalar_prior, weight=getattr(args, "prior_weight", 100.0))
        return variables

    variables = start(init)
    if variables.prior_skipped:
        log("  no network prior on " + ", ".join(variables.prior_skipped) + " (network interval beyond the training "
            "range)")
        report["prior_skipped"] = list(variables.prior_skipped)
    score = refiner.register(variables)
    before = image_metrics(refiner, variables)
    report["initial"] = {"source": source, "params": pspace.to_dict(variables.physical()), "metrics": before,
                         "registry_score": score}
    comparison_figure(refiner, variables, os.path.join(args.out, "comparison_initial.png"),
                      title=f"initial: {source}")
    log(f"  initial: real-space corr {before['real_space_corr']:.3f}, log-FFT corr {before['log_fft_corr']:.3f}, "
        f"peaks {before['peaks']}")

    if not getattr(args, "no_twins", False) and not args.no_refine:
        variables, candidates = screen_twins(refiner, pspace, init, start, source, args.iterations, log=log)
        if candidates:
            report["candidates"] = candidates
    if not args.no_refine:
        refiner.fit(variables, iterations=args.iterations, log=log)
    elif not getattr(args, "no_registry_polish", False):
        before, after = refiner.polish_registry(variables)
        log(f"  registry polished (translations only): real-space loss {before:.4f} -> {after:.4f}")
    with torch.no_grad():
        final = {k: v.detach() for k, v in variables.physical().items()}
    after = image_metrics(refiner, variables)
    fit = pspace.to_dict(final)
    derived = {k: float(v[0]) for k, v in pspace.derived(final).items()}
    uncertainties = refiner.laplace(variables) if not args.no_refine else {}
    if truth is not None:
        report["truth_comparison"] = compare_with_truth(pspace, final, truth)
        log(("refined fit" if not args.no_refine else "estimate (network + registry)") + " vs truth:\n"
            + format_comparison(report["truth_comparison"]))
    report["fit"] = fit
    report["derived"] = derived
    report["laplace_std"] = uncertainties
    if uncertainties and use_network:
        path = os.path.join(os.path.dirname(os.path.abspath(checkpoints[0])), CALIBRATION_FILE)
        if os.path.exists(path):
            with open(path) as f:
                calibration = json.load(f)
            report["refined"] = calibrated_intervals(pspace, final, uncertainties, calibration)
            report["refined"]["calibration"] = {"file": path, "n_images": calibration.get("n")}
            log("refined parameters (68 % intervals calibrated on synthetic images):\n" + "\n".join(
                f"  {k:14s} {v['value']:10.5g}  [{v['low68']:.5g}, {v['high68']:.5g}]"
                for k, v in report["refined"]["scalar"].items()) + "\n" + "\n".join(
                f"  {k:14s} {v['value']:10.5g}  +- {v['std']:.3g} deg" for k, v in report["refined"]["angle"].items()))
        else:
            log(f"  (no {CALIBRATION_FILE} next to the network: the Laplace uncertainties in report.json are lower "
                f"bounds; see `mylattice-ml calibrate-refine`)")
    report["metrics"] = after
    with open(os.path.join(args.out, "fit.json"), "w") as f:
        json.dump(fit, f, indent=1)
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(report, f, indent=1, default=float)
    comparison_figure(refiner, variables, os.path.join(args.out, "comparison.png"),
                      title=f"refined from the {source}" if not args.no_refine else source)
    export_script(fit, os.path.join(args.out, "reconstruct_main.py"), gen.grid, source=image.meta.get("path", ""))
    save_arrays(refiner, variables, os.path.join(args.out, "arrays.npz"))
    log(f"  final:   real-space corr {after['real_space_corr']:.3f}, log-FFT corr {after['log_fft_corr']:.3f}, "
        f"peaks {after['peaks']}")
    log("fit: " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in derived.items()}))
    log(f"outputs in {os.path.abspath(args.out)}")
    return report
