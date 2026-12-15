"""Reconstruction of an experimental image from fitted parameters: metrics, figures, mylattice script."""
import math
import time

import numpy as np
import torch
from scipy import ndimage

from ..plotting import MEASURED_COLOR, group_colors, group_of
from .preprocess import full_plane


def predicted_peaks(refiner, variables, rel_threshold=0.02):
    """Apparent wavevectors (half plane kx >= 0), amplitudes, orders and lattice masks of the model."""
    spectrum = refiner.spectrum
    with torch.no_grad():
        p = variables.physical()
        fwd = refiner.gen.pspace.to_forward(p, spectrum)
        q = spectrum.wavevectors(fwd["recip"].double())[0]
        c_re, c_im, _ = spectrum.coefficients(fwd["amps"], fwd["s"], fwd["c"], None)
        amp = torch.sqrt(c_re ** 2 + c_im ** 2)[0]
        from .torch_spectral import vacuum_decay
        amp = amp * vacuum_decay(torch.sqrt((q * q).sum(-1))[None], fwd["z"].double(), spectrum.kappa)[0]
        q_app = q @ fwd["warp"][0].double()
    q_app = q_app.numpy()
    amp = amp.numpy()
    flip = q_app[:, 0] < 0
    q_app[flip] *= -1
    kmax = refiner.pre.fft.kmax
    keep = (amp > rel_threshold * amp.max()) & (np.abs(q_app) <= kmax).all(axis=1) & (np.hypot(*q_app.T) > 0.08)
    return {"q": q_app[keep], "amplitude": amp[keep], "order": spectrum.key_min_order[keep],
            "mask": spectrum.key_lattice_mask[keep]}


def experimental_peaks(refiner, snr=6.0, size=7):
    """Local maxima of the smoothed experimental power spectrum well above its background."""
    power = ndimage.gaussian_filter(refiner.power_exp_raw.numpy(), 1.0)
    background = refiner.background.numpy()
    mask = refiner.mask.numpy()
    local = power == ndimage.maximum_filter(power, size=size)
    ratio = power / background
    sel = local & mask & (ratio > snr)
    fx = refiner.pre.fft
    KX, KY = np.meshgrid(fx.kx, fx.ky)
    order = np.argsort(-ratio[sel])
    return {"q": np.c_[KX[sel], KY[sel]][order], "ratio": ratio[sel][order]}


def peak_metrics(pred, exp, dk):
    """Position RMS of matched peaks, recall of experimental peaks and precision of predicted ones."""
    if len(exp["q"]) == 0 or len(pred["q"]) == 0:
        return {"n_exp": len(exp["q"]), "n_pred": len(pred["q"])}
    d = np.linalg.norm(exp["q"][:, None, :] - pred["q"][None, :, :], axis=-1)
    tol = 2.5 * dk
    nearest = d.min(axis=1)
    matched = nearest < tol
    return {"n_exp": int(len(exp["q"])), "n_pred": int(len(pred["q"])),
            "recall": float(matched.mean()), "precision": float((d.min(axis=0) < tol).mean()),
            "rms_position": float(np.sqrt(np.mean(nearest[matched] ** 2))) if matched.any() else None,
            "tolerance": float(tol)}


def image_metrics(refiner, variables):
    """Correlations in real space and of the log power spectra, and peak metrics."""
    with torch.no_grad():
        sim = refiner.simulate(variables)
        alpha, beta = refiner.contrast(sim)
        model = alpha * sim + beta
        exp = refiner.exp
        real_corr = float(torch.corrcoef(torch.stack([exp.flatten(), model.flatten()]))[0, 1])
        power_sim = refiner._power((sim / sim.std())[None])[0]
        scale = refiner.power_exp_raw[refiner.mask].mean() / power_sim[refiner.mask].mean()
        model_power = scale * torch.exp(2 * variables.gain()) * power_sim + refiner.background
        a = torch.log(refiner._smooth(refiner.power_exp_raw[None], 1.0)[0][refiner.mask])
        b = torch.log(refiner._smooth(model_power[None], 1.0)[0][refiner.mask])
        fft_corr = float(torch.corrcoef(torch.stack([a, b]))[0, 1])
    fx = refiner.pre.fft
    dk = float(fx.kx[1] - fx.kx[0])
    peaks = peak_metrics(predicted_peaks(refiner, variables), experimental_peaks(refiner), dk)
    return {"real_space_corr": real_corr, "log_fft_corr": fft_corr, "contrast": float(alpha), "peaks": peaks}


def model_arrays(refiner, variables):
    """
    Reconstruction of the (preprocessed) experimental image by the model, on the network grid:
    experiment, model (simulation scaled to the image by least squares), residual, and the power spectra of the
    experiment, of the model with the experimental background, and of the residual (half plane kx >= 0, as
    refiner.pre.fft). The residual is the difference of the images, so its spectrum is free of the waves that the
    model reproduces with their phase: what remains is noise, defects, misfit and any modulation not in the model.
    """
    with torch.no_grad():
        sim = refiner.simulate(variables)
        alpha, beta = refiner.contrast(sim)
        model = (alpha * sim + beta).numpy()
        power_sim = refiner._power((sim / sim.std())[None])[0]
        scale = refiner.power_exp_raw[refiner.mask].mean() / power_sim[refiner.mask].mean()
        model_power = (scale * torch.exp(2 * variables.gain()) * power_sim + refiner.background).numpy()
        power_residual = refiner._power((refiner.exp - (alpha * sim + beta))[None])[0].numpy()
    exp = refiner.exp.numpy()
    return {"experiment": exp, "model": model, "residual": exp - model,
            "power_experiment": refiner.power_exp_raw.numpy(), "power_model": model_power,
            "power_residual": power_residual}


def comparison_figure(refiner, variables, path, title=""):
    """Experiment / reconstruction / residual and their power spectra (path: file name or file-like object)."""
    from matplotlib.figure import Figure
    arrays = model_arrays(refiner, variables)
    exp, model, model_power = arrays["experiment"], arrays["model"], arrays["power_model"]
    fx = refiner.pre.fft
    L = refiner.grid.size / 2
    log_exp, kx_full = full_plane(np.log(ndimage.gaussian_filter(refiner.power_exp_raw.numpy(), 0.7)), fx.kx)
    log_model, _ = full_plane(np.log(model_power), fx.kx)
    ext = [kx_full[0], kx_full[-1], fx.ky[0], fx.ky[-1]]
    vmin, vmax = np.percentile(log_exp, [50, 99.9])
    fig = Figure(figsize=(15, 9.5))
    axes = fig.subplots(2, 3)
    lim = np.percentile(np.abs(exp), 99.5)
    for ax, img, t in zip(axes[0], [exp, model, exp - model], ["experiment", "reconstruction", "residual"]):
        ax.imshow(img, origin="lower", cmap="Blues_r" if t != "residual" else "coolwarm",
                  extent=[-L, L, -L, L], vmin=-lim, vmax=lim)
        ax.set_title(t)
        ax.set_xlabel("x (A)")
    axes[1, 0].imshow(log_exp, origin="lower", cmap="inferno", extent=ext, vmin=vmin, vmax=vmax, aspect="equal")
    axes[1, 0].set_title("experiment log|F|^2")
    axes[1, 1].imshow(log_model, origin="lower", cmap="inferno", extent=ext, vmin=vmin, vmax=vmax, aspect="equal")
    axes[1, 1].set_title("model log|F|^2 (with background)")
    axes[1, 2].imshow(log_exp, origin="lower", cmap="gray", extent=ext, vmin=vmin, vmax=vmax, aspect="equal")
    pred = predicted_peaks(refiner, variables)
    names = [lat.name for lat in refiner.gen.pspace.system.lattices]
    labelled = set()
    groups = [group_of(int(order), [names[l] for l in range(len(names)) if int(mask) >> l & 1])
              for order, mask in zip(pred["order"], pred["mask"])]
    colors = group_colors(groups, names)                 # every group of the figure its own colour
    for q, label in zip(pred["q"], groups):
        color = colors[label]
        for sign in (1, -1):
            axes[1, 2].scatter(*(sign * q), s=55, facecolors="none", edgecolors=color, linewidths=1.0,
                               label=label if label not in labelled else None)
            labelled.add(label)
    exp_peaks = experimental_peaks(refiner)
    if len(exp_peaks["q"]):
        both = np.concatenate([exp_peaks["q"], -exp_peaks["q"]])
        axes[1, 2].scatter(both[:, 0], both[:, 1], s=8, c=MEASURED_COLOR, marker="x", label="experimental peaks")
    axes[1, 2].legend(fontsize=7, loc="upper right")
    axes[1, 2].set_title("predicted harmonics on the experiment")
    for ax in axes[1]:
        ax.set_xlabel("kx (1/A)")
    if title:
        fig.suptitle(title, fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
    else:
        fig.tight_layout()
    fig.savefig(path, dpi=110)


def export_script(fit, path, grid, source=""):
    """
    Write a mylattice script that reproduces the fitted density: with the Layer/Heterostructure API for fits with
    the exponential law (beta, gamma), with the low-level get_density otherwise.
    """
    head = f"# Generated by mylattice.ml on {time.strftime('%Y-%m-%d %H:%M')}" + (f" from {source}" if source else "")
    if "beta" in fit and "gamma" in fit:
        from ..heterostructure import Heterostructure
        text = Heterostructure.from_fit(fit).to_python(size=grid.n * grid.dx, pixels=grid.n)
        with open(path, "w") as f:
            f.write(head + "\n" + text)
        return
    lines = [head,
             "# get_density uses x = linspace(-L/2, L/2, N): scan_area = (N - 1) * dx reproduces the pixel size",
             "from mylattice import Lattice2D, MultiLattice", ""]
    names = []
    for name, entry in fit["lattices"].items():
        var = "lattice_" + "".join(ch if ch.isalnum() else "_" for ch in name)
        names.append(var)
        extra = f", b={entry['b']:.5f}" if "b" in entry else ""
        lines.append(f"{var} = Lattice2D(lattice_type={entry['type']!r}, a={entry['a']:.5f}{extra}, "
                     f"alpha={entry['angle']:.4f})")
    intensity = ", ".join(f"{e['amplitude']:.5g}" for e in fit["lattices"].values())
    lines += [f"multi_lattice = MultiLattice([{', '.join(names)}], intensity=[{intensity}])", "",
              "multi_lattice.get_density(",
              f"    grid_size={grid.n}, scan_area={(grid.n - 1) * grid.dx:.4f},",
              f"    order={len(fit['s'])},",
              f"    self_factors=[{', '.join(f'{v:.5g}' for v in fit['s'])}],",
              f"    cross_factors=[{', '.join(f'{v:.5g}' for v in fit['c'])}],",
              f"    vacuum_decay=True, z_tip={fit['z']:.4f},",
              *([f"    cross_weights='multinomial',  # exponential law: beta = {fit['beta']:.5g}, "
                 f"gamma = {fit['gamma']:.5g}"] if fit.get("cross_weights") == "multinomial" else []),
              "    get_FFT=True, use_window=True, window='circular', mark_orders=True,",
              ")",
              "# Not represented by get_density:",
              f"#   lattice translations (fractional) frac = {np.round(fit['frac'], 4).tolist()}",
              "#   (MultiLattice.compute_density(..., frac_shifts=frac) reproduces the registry)",
              f"#   scan drift (e1, e2) = {np.round(fit['drift'], 5).tolist()}  [r_sample = M r_image]"]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def save_arrays(refiner, variables, path):
    """Images, spectra and peak lists of a fit (for figures and Veusz data files)."""
    arrays = model_arrays(refiner, variables)
    model, model_power = arrays["model"], arrays["power_model"]
    pred = predicted_peaks(refiner, variables)
    exp_peaks = experimental_peaks(refiner)
    fx = refiner.pre.fft
    np.savez_compressed(path, experiment=refiner.exp.numpy(), model=model, residual=refiner.exp.numpy() - model,
                        x=refiner.grid.coords().numpy(), kx=fx.kx, ky=fx.ky,
                        log_power_experiment=np.log(refiner.power_exp_raw.numpy()),
                        log_power_model=np.log(model_power),
                        log_power_residual=np.log(np.maximum(arrays["power_residual"], 1e-30)),
                        pred_q=pred["q"], pred_amplitude=pred["amplitude"], pred_order=pred["order"],
                        pred_mask=pred["mask"], exp_q=exp_peaks["q"], exp_ratio=exp_peaks["ratio"])
