"""Benchmark of a trained network on a fixed synthetic set (errors, calibration, identifiability)."""
import json
import math
import os

import numpy as np
import torch

from .train import amp_dtype_for, get_recipe, load_model, predict

SPLIT_SEEDS = {"val": 12345, "test": 777, "bench_manual": 4242}


def apply_calibration(out, calibration):
    """Scale predicted uncertainties by the post-hoc factors stored in the checkpoint."""
    if not calibration:
        return out
    out = dict(out)
    out["logvar"] = out["logvar"] + 2 * torch.log(calibration["scalar"].float())
    out["kappa"] = out["kappa"] / calibration["angle"].float() ** 2
    return out


def evaluate_outputs(out, recipe_params, pspace, info=None):
    """Errors and coverage of network outputs against the true parameters of a set."""
    targets = pspace.encode(recipe_params)
    t_scalar = targets["scalar"].float()
    t_angle = targets["angle"].float()
    report = {"n": int(t_scalar.shape[0]), "scalar": {}, "angle": {}, "derived": {}}
    sd = torch.exp(0.5 * out["logvar"])
    z = (out["mu"] - t_scalar) / sd
    std = pspace.scalar_std.float()
    for j, (name, prior, _, _) in enumerate(pspace.scalars):
        err = (out["mu"][:, j] - t_scalar[:, j]) * std[j]                 # transformed units
        entry = {"cover68": float((z[:, j].abs() < 1).float().mean()),
                 "cover95": float((z[:, j].abs() < 2).float().mean()),
                 "prior_std": float(std[j])}
        if prior.is_log:
            rel = torch.exp(err.abs()) - 1
            entry.update(median_rel_err=float(rel.median()), rmse_log=float(torch.sqrt((err ** 2).mean())),
                         skill=float(1 - torch.sqrt((err ** 2).mean()) / std[j]))
        else:
            entry.update(median_abs_err=float(err.abs().median()), rmse=float(torch.sqrt((err ** 2).mean())),
                         skill=float(1 - torch.sqrt((err ** 2).mean()) / std[j]))
        report["scalar"][name] = entry
    periods = pspace.angle_periods().float()
    psi = torch.atan2(out["angle"][..., 1], out["angle"][..., 0])
    dpsi = torch.remainder(psi - t_angle + math.pi, 2 * math.pi) - math.pi
    for j, name in enumerate(pspace.angle_names):
        deg = dpsi[:, j].abs() * periods[j] / (2 * math.pi)
        sigma = 1 / torch.sqrt(out["kappa"][:, j].clamp_min(1e-6))
        report["angle"][name] = {"median_deg": float(deg.median()), "p90_deg": float(deg.quantile(0.9)),
                                 "cover68": float((dpsi[:, j].abs() < sigma).float().mean()),
                                 "cover95": float((dpsi[:, j].abs() < 2 * sigma).float().mean())}
    if z.shape[1] > 1:
        report["error_correlation"] = {"names": pspace.scalar_names,
                                       "matrix": np.round(np.corrcoef(z.T.numpy()), 3).tolist()}
    # derived quantities from the decoded parameters
    decoded = pspace.decode(out["mu"], out["logvar"], out["angle"], out["kappa"], out.get("aux_mu"))["params"]
    true = pspace.derived({k: v.cpu() for k, v in recipe_params.items()})
    pred = pspace.derived(decoded)
    for key in true:
        if key.startswith("twist.") or key.startswith("moire_angle."):
            period = pspace.system.lattice(key.split(".", 1)[1]).period if key.startswith("twist.") else 60.0
            err = torch.remainder(pred[key] - true[key] + period / 2, period) - period / 2
            report["derived"][key] = {"median_abs_err": float(err.abs().median())}
        else:
            rel = (pred[key] / true[key] - 1).abs() if key.startswith(("moire.", "ratio.", "a_cal.")) else \
                (pred[key] - true[key]).abs()
            report["derived"][key] = {"median_err": float(rel.median())}
    if info and "white_noise" in info:
        noise = info["white_noise"].float()
        edges = torch.quantile(noise, torch.tensor([1 / 3, 2 / 3]))
        bins = torch.bucketize(noise, edges)
        report["vs_noise"] = {}
        for b, label in enumerate(["low", "mid", "high"]):
            sel = bins == b
            report["vs_noise"][label] = {
                "noise": [float(noise[sel].min()), float(noise[sel].max())],
                **{f"deg.{n}": float((dpsi[sel, j].abs() * periods[j] / (2 * math.pi)).median())
                   for j, n in enumerate(pspace.angle_names)},
                **{f"z.{n}": float(((out["mu"][sel, j] - t_scalar[sel, j]) * std[j]).abs().median())
                   for j, n in enumerate(pspace.scalar_names)}}
    return report


def evaluate(checkpoint, split="test", n=4096, device=None, out_dir=None, log=print):
    """Evaluate best.pt on a recipe set; writes metrics_<split>.json and figures."""
    model, config, generator, state = load_model(checkpoint, device or "cpu")
    recipe = get_recipe(config, generator, split, n, SPLIT_SEEDS.get(split, 99), log=log)
    images, info = generator.recipe_images(recipe)
    images, info = images[:n], {k: v[:n] for k, v in info.items()}
    params = {k: v[:n] for k, v in recipe["params"].items()}
    raw = predict(model, generator, images, amp_dtype=amp_dtype_for(generator.device))
    out = apply_calibration(raw, state.get("calibration"))
    report = evaluate_outputs(out, params, generator.pspace, info)
    report["uncalibrated"] = {name: {k: v for k, v in entry.items() if k.startswith("cover")}
                              for name, entry in evaluate_outputs(raw, params, generator.pspace)["scalar"].items()}
    report["checkpoint"] = {"path": os.path.abspath(checkpoint), "step": state.get("step")}
    out_dir = out_dir or os.path.dirname(os.path.abspath(checkpoint))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"metrics_{split}.json"), "w") as f:
        json.dump(report, f, indent=1)
    plot_report(out, params, generator.pspace, os.path.join(out_dir, f"scatter_{split}.png"))
    targets = generator.pspace.encode(params)
    np.savez_compressed(os.path.join(out_dir, f"predictions_{split}.npz"),
                        mu=out["mu"].numpy(), logvar=out["logvar"].numpy(), angle=out["angle"].numpy(),
                        kappa=out["kappa"].numpy(), target_scalar=targets["scalar"].numpy(),
                        target_angle=targets["angle"].numpy(), scalar_names=np.array(generator.pspace.scalar_names),
                        angle_names=np.array(generator.pspace.angle_names),
                        angle_periods=generator.pspace.angle_periods().numpy(),
                        scalar_mean=generator.pspace.scalar_mean.numpy(), scalar_std=generator.pspace.scalar_std.numpy(),
                        scalar_log=np.array([prior.is_log for _, prior, _, _ in generator.pspace.scalars]),
                        white_noise=info.get("white_noise", torch.zeros(0)).numpy())
    log(summary(report))
    return report


def summary(report):
    lines = [f"n = {report['n']}"]
    for name, e in report["scalar"].items():
        err = e.get("median_rel_err", e.get("median_abs_err"))
        kind = "rel" if "median_rel_err" in e else "abs"
        lines.append(f"  {name:14s} median {kind} err {err:9.4f}  skill {e['skill']:6.3f}  "
                     f"cover68 {e['cover68']:.2f}  cover95 {e['cover95']:.2f}")
    for name, e in report["angle"].items():
        lines.append(f"  {name:14s} median err {e['median_deg']:7.3f} deg  p90 {e['p90_deg']:7.3f}  "
                     f"cover68 {e['cover68']:.2f}")
    for name, e in report.get("derived", {}).items():
        value = e.get("median_abs_err", e.get("median_err"))
        lines.append(f"  {name:22s} median err {value:.4f}")
    return "\n".join(lines)


def plot_report(out, params, pspace, path, max_points=2000):
    """Scatter plots of predicted vs true targets (transformed scalars and angles)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    targets = pspace.encode(params)
    S, A = pspace.n_scalar, pspace.n_angle
    cols = 5
    rows = int(math.ceil((S + A) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.0 * rows), squeeze=False)
    k = slice(0, max_points)
    mean, std = pspace.scalar_mean.float(), pspace.scalar_std.float()
    for j, (name, prior, _, _) in enumerate(pspace.scalars):
        ax = axes.flat[j]
        t = targets["scalar"][k, j] * std[j] + mean[j]
        p = out["mu"][k, j] * std[j] + mean[j]
        if prior.is_log:
            t, p = torch.exp(t), torch.exp(p)
            ax.set_xscale("log")
            ax.set_yscale("log")
        ax.scatter(t, p, s=2, alpha=0.4)
        lo, hi = float(min(t.min(), p.min())), float(max(t.max(), p.max()))
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
        ax.set_title(name, fontsize=9)
    periods = pspace.angle_periods().float()
    for j, name in enumerate(pspace.angle_names):
        ax = axes.flat[S + j]
        t = targets["angle"][k, j] * periods[j] / (2 * math.pi)
        p = torch.remainder(torch.atan2(out["angle"][k, j, 1], out["angle"][k, j, 0]), 2 * math.pi) \
            * periods[j] / (2 * math.pi)
        ax.scatter(t, p, s=2, alpha=0.4)
        ax.plot([0, periods[j]], [0, periods[j]], "k--", lw=0.8)
        ax.set_title(f"{name} (deg)", fontsize=9)
    for ax in axes.flat[S + A:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
