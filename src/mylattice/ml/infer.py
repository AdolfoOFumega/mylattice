"""Inference on an experimental image: NN estimate (or manual fit) -> registry -> refinement -> report."""
import json
import math
import os

import numpy as np
import torch

from .config import load_config
from .generator import SyntheticGenerator
from .io import experiment_image, to_grid
from .reconstruct import comparison_figure, export_script, image_metrics
from .refine import FitVariables, Refiner


def network_estimate(checkpoints, stm_image, log=print):
    """Ensemble prediction (mixture of the members) for one STMImage, resampled to each training grid."""
    from .evaluate import apply_calibration
    from .train import load_model, predict
    outs, pspace = [], None
    for path in checkpoints:
        model, config, gen, state = load_model(path, "cpu")
        image = to_grid(stm_image, gen.grid)
        out = predict(model, gen, torch.tensor(image[None].copy(), dtype=torch.float32))
        outs.append(apply_calibration(out, state.get("calibration")))
        pspace = gen.pspace
        log(f"  network {path}: step {state.get('step')}")
    mu = torch.stack([o["mu"] for o in outs])
    var = torch.stack([torch.exp(o["logvar"]) for o in outs]).mean(0) + mu.var(0, unbiased=False)
    unit = torch.stack([o["angle"] / o["angle"].norm(dim=-1, keepdim=True) for o in outs])
    resultant = unit.mean(0)
    R = resultant.norm(dim=-1).clamp(1e-6, 1.0)
    kappa = 1.0 / (torch.stack([1.0 / o["kappa"] for o in outs]).mean(0) + 2 * (1 - R))
    aux = torch.stack([o["aux_mu"] for o in outs]).mean(0)
    return pspace.decode(mu.mean(0), torch.log(var), resultant, kappa, aux)


def reference_init(pspace, config):
    """Manual fit as initial parameters; its Gaussian blur becomes an effective vacuum decay."""
    params = pspace.from_dict(config.reference_fit)
    blur = float(params["blur"][0])
    if blur > 0 and pspace.system.blur.is_fixed:
        # exp(-sigma^2 q^2 / 2) ~ exp(-z q^2 g(q)) with g ~ 0.2 / A over the observed q range
        params["z"] = params["z"] + 2.4 * blur ** 2
        params["blur"] = torch.zeros_like(params["blur"])
    return params


def run_inference(args, use_network=True, log=print):
    config = load_config(args.config)
    gen = SyntheticGenerator(config, "cpu")
    pspace = gen.pspace
    image = experiment_image(config, args.image)
    exp = to_grid(image, gen.grid)
    os.makedirs(args.out, exist_ok=True)
    report = {"image": {k: v for k, v in image.meta.items() if k != "scale_bar"},
              "pixel_size_image": image.dx, "grid": {"pixels": gen.grid.n, "pixel_size": gen.grid.dx}}
    log(f"{image} -> {gen.grid} ({gen.grid.size:.1f} A)")

    if use_network:
        from .train import run_dir
        checkpoints = args.checkpoint or [os.path.join(run_dir(config), "best.pt")]
        decoded = network_estimate(checkpoints, image, log=log)
        init = decoded["params"]
        report["network"] = {
            "scalar": {k: {"value": float(v[0][0]), "low68": float(v[2][0]), "high68": float(v[3][0])}
                       for k, v in decoded["scalar"].items()},
            "angle": {k: {"value": float(v[0][0]), "std": float(v[1][0])} for k, v in decoded["angle"].items()},
            "aux": {k: float(v[0]) for k, v in decoded["aux"].items()}}
        source = "network"
    elif args.init == "reference":
        init = reference_init(pspace, config)
        source = "reference fit"
    else:
        with open(args.init) as f:
            init = pspace.from_dict(json.load(f))
        source = args.init
    log(f"initial parameters from the {source}")

    refiner = Refiner(gen, exp)
    variables = FitVariables(pspace, init)
    score = refiner.register(variables)
    before = image_metrics(refiner, variables)
    report["initial"] = {"source": source, "params": pspace.to_dict(variables.physical()), "metrics": before,
                         "registry_score": score}
    comparison_figure(refiner, variables, os.path.join(args.out, "comparison_initial.png"),
                      title=f"initial: {source}")
    log(f"  initial: real-space corr {before['real_space_corr']:.3f}, log-FFT corr {before['log_fft_corr']:.3f}, "
        f"peaks {before['peaks']}")

    if not args.no_refine:
        refiner.fit(variables, iterations=args.iterations, log=log)
    with torch.no_grad():
        final = {k: v.detach() for k, v in variables.physical().items()}
    after = image_metrics(refiner, variables)
    fit = pspace.to_dict(final)
    derived = {k: float(v[0]) for k, v in pspace.derived(final).items()}
    uncertainties = refiner.laplace(variables) if not args.no_refine else {}
    report["fit"] = fit
    report["derived"] = derived
    report["laplace_std"] = uncertainties
    report["metrics"] = after
    with open(os.path.join(args.out, "fit.json"), "w") as f:
        json.dump(fit, f, indent=1)
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(report, f, indent=1, default=float)
    comparison_figure(refiner, variables, os.path.join(args.out, "comparison.png"),
                      title=f"refined from the {source}" if not args.no_refine else source)
    export_script(fit, os.path.join(args.out, "reconstruct_main.py"), gen.grid, source=image.meta.get("path", ""))
    log(f"  final:   real-space corr {after['real_space_corr']:.3f}, log-FFT corr {after['log_fft_corr']:.3f}, "
        f"peaks {after['peaks']}")
    log("fit: " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in derived.items()}))
    log(f"outputs in {os.path.abspath(args.out)}")
    return report
