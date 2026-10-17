"""Figure draft and Veusz data files for the paper section "ML inference of the model parameters".

Inputs (outputs of the mylattice.ml commands for the Fig. 1 system):
    --example DIR   `infer ... --truth` output of a synthetic measurement (arrays.npz, report.json)
    --run DIR       trained network run with `evaluate` outputs (predictions_test.npz, metrics_test.json)
    --sweep FILE    `noise-sweep` output (noise_sweep.json)
Writes Figure_ML_fig1.pdf/.png and text data files (one per panel) to --out.

    python examples/ml/fig1_bilayer/paper_figure.py --example EX --run RUN --sweep SWEEP --out OUT
"""
import argparse
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PARAMS = [("a.I", "$a^{I}$"), ("a.II", "$a^{II}$"), ("twist.II", r"$\alpha$"), ("A.II", "$A_{II}$"),
          ("s2", "$s_2$"), ("c2", "$c_2$"), ("s3", "$s_3$"), ("c3", "$c_3$"), ("z", "$z$")]
# colour code of Fig. 1 of the paper: g1 of lattice I red, of lattice II blue, g2 green, g3 yellow
FIG1_COLORS = {"I": "red", "II": "dodgerblue", 2: "limegreen", 3: "gold", 4: "violet"}
K_RANGE = 2.2          # 1/Angstrom shown in the FFT panels (Fig. 1 window)


def save_map(path, x, y, values, header):
    X, Y = np.meshgrid(x, y)
    np.savetxt(path, np.column_stack((X.ravel(), Y.ravel(), values.ravel())), header=header, fmt="%.6e",
               delimiter="\t")


def _unit(img):
    return (img - img.min()) / np.ptp(img)


def panel_example(axes, example, out):
    """(a) measurement, (b) FFT with the inferred harmonics, (c) reconstruction, (d) residual."""
    data = np.load(os.path.join(example, "arrays.npz"))
    x, kx, ky = data["x"], data["kx"], data["ky"]
    L = (x[-1] + 0.5 * (x[1] - x[0])) / 10
    panels = ((axes[0], _unit(data["experiment"]), "synthetic measurement", "afmhot", (0, 1)),
              (axes[2], _unit(data["model"]), "reconstruction", "afmhot", (0, 1)),
              (axes[3], data["residual"] / np.ptp(data["experiment"]), "residual", "coolwarm", (-0.3, 0.3)))
    for ax, img, title, cmap, (vmin, vmax) in panels:
        ax.imshow(img, origin="lower", cmap=cmap, extent=[-L, L, -L, L], vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("x (nm)", fontsize=8)
    for key in ("experiment", "model", "residual"):
        save_map(os.path.join(out, f"example_{key}.txt"), x, x, data[key], "x(A)\ty(A)\tvalue")
    # full plane from the half plane: |F(-k)| = |F(k)| for a real image
    half = data["log_power_experiment"]
    logp = np.concatenate([half[::-1, :0:-1], half], axis=1)
    kx_full = np.concatenate([-kx[:0:-1], kx])
    sel_x, sel_y = np.abs(kx_full) <= K_RANGE, np.abs(ky) <= K_RANGE
    crop = logp[np.ix_(sel_y, sel_x)]
    lo, hi = np.percentile(crop, [40, 99.9])
    ax = axes[1]
    ax.imshow(np.clip((crop - lo) / (hi - lo), 0, 1), origin="lower", cmap="inferno",
              extent=[kx_full[sel_x][0], kx_full[sel_x][-1], ky[sel_y][0], ky[sel_y][-1]])
    amp = data["pred_amplitude"]
    strong = amp >= 0.02 * amp.max()
    labelled = set()
    for q, order, mask in zip(data["pred_q"][strong], data["pred_order"][strong], data["pred_mask"][strong]):
        if order <= 1:
            name = "I" if int(mask) == 1 else "II"
            color, label = FIG1_COLORS[name], f"$g_1^{{{name}}}$"
        else:
            color, label = FIG1_COLORS.get(int(order), "violet"), f"$g_{order}$"
        for sign in (1, -1):
            qx, qy = sign * q
            if max(abs(qx), abs(qy)) > K_RANGE:
                continue
            ax.scatter(qx, qy, s=26, facecolors="none", edgecolors=color, linewidths=0.9,
                       label=label if label not in labelled else None)
            labelled.add(label)
    ax.legend(fontsize=6, loc="upper right", framealpha=0.5, handletextpad=0.2)
    ax.set_title("FFT + inferred harmonics", fontsize=9)
    ax.set_xlabel("$k_x$ (1/\u00c5)", fontsize=8)
    save_map(os.path.join(out, "example_fft_logpower.txt"), kx_full, ky, logp, "kx(1/A)\tky(1/A)\tlog_power")
    np.savetxt(os.path.join(out, "example_inferred_harmonics.txt"),
               np.column_stack((data["pred_q"], data["pred_order"], data["pred_mask"], data["pred_amplitude"])),
               header="kx\tky\torder\tlattice_mask(1=I,2=II,3=both)\tamplitude", fmt="%.6e", delimiter="\t")


def panel_parameters(ax, example, out):
    """Inferred / true for the worked example: network (with 68 % interval) and refined."""
    with open(os.path.join(example, "report.json")) as f:
        report = json.load(f)
    truth_nn = report.get("truth_comparison_network", {})
    truth_ref = report.get("truth_comparison", {})
    network = report.get("network", {})
    rows = []
    for i, (key, label) in enumerate(PARAMS):
        if key not in truth_ref:
            continue
        t = truth_ref[key]["true"]
        nn = truth_nn.get(key, {}).get("fit")
        ref = truth_ref[key]["fit"]
        lo = hi = None
        scalar_key = {"twist.II": None, "a.I": "a.I", "a.II": "a.II", "A.II": "A.II"}.get(key, key)
        if scalar_key and scalar_key in network.get("scalar", {}):
            lo, hi = network["scalar"][scalar_key]["low68"], network["scalar"][scalar_key]["high68"]
        elif key == "twist.II" and "dtheta.II" in network.get("angle", {}):
            sd = network["angle"]["dtheta.II"]["std"]
            lo, hi = nn - sd, nn + sd
        if key in ("twist.II", "z"):
            # angles and z: plot differences (deg, A)
            y_nn = None if nn is None else nn - t
            y_ref = ref - t
            err = None if lo is None else [[y_nn - (lo - t)], [(hi - t) - y_nn]]
        else:
            y_nn = None if nn is None else nn / t
            y_ref = ref / t
            err = None if lo is None else [[y_nn - lo / t], [hi / t - y_nn]]
        rows.append((key, t, nn, lo, hi, ref))
        if y_nn is not None:
            ax.errorbar(i, y_nn, yerr=err, fmt="o", color="tab:blue", ms=4, capsize=2,
                        label="network" if i == 0 else None)
        ax.plot(i, y_ref, "s", color="tab:red", ms=4, label="network + refinement" if i == 0 else None)
    ax.axhline(1.0, color="k", lw=0.6, ls="--")
    ax.axhline(0.0, color="gray", lw=0.4, ls=":")
    ax.set_xticks(range(len(PARAMS)))
    ax.set_xticklabels([label for _, label in PARAMS])
    ax.set_ylabel("inferred / true  (angle, z: difference)", fontsize=8)
    ax.legend(fontsize=7)
    with open(os.path.join(out, "example_parameters.csv"), "w") as f:
        f.write("parameter,true,network,network_low68,network_high68,refined\n")
        for row in rows:
            f.write(",".join("" if v is None else (v if isinstance(v, str) else f"{v:.6g}") for v in row) + "\n")


def panel_scatter(axes, run, out, names=("dtheta.II", "a.II", "c2", "s2")):
    data = np.load(os.path.join(run, "predictions_test.npz"))
    scalar_names = list(data["scalar_names"])
    angle_names = list(data["angle_names"])
    for ax, name in zip(axes, names):
        if name in angle_names:
            j = angle_names.index(name)
            p = data["angle_periods"][j]
            t = data["target_angle"][:, j] * p / (2 * np.pi)
            vec = data["angle"][:, j]
            pred = np.mod(np.arctan2(vec[:, 1], vec[:, 0]), 2 * np.pi) * p / (2 * np.pi)
            sd = p / (2 * np.pi) / np.sqrt(data["kappa"][:, j])
            t = (t + 0.5 * p) % p - 0.5 * p
            pred = t + ((pred - t + 0.5 * p) % p - 0.5 * p)
            label = "twist (deg)"
        else:
            j = scalar_names.index(name)
            mean, std = data["scalar_mean"][j], data["scalar_std"][j]
            t = data["target_scalar"][:, j] * std + mean
            pred = data["mu"][:, j] * std + mean
            sd = np.exp(0.5 * data["logvar"][:, j]) * std
            if data["scalar_log"][j]:
                t, pred = np.exp(t), np.exp(pred)
                if not name.startswith(("a.", "b.")):          # lattice constants: narrow range, linear axes
                    ax.set_xscale("log")
                    ax.set_yscale("log")
            label = name
        k = slice(0, 3000)
        sc = ax.scatter(t[k], pred[k], c=sd[k], s=2, cmap="viridis", alpha=0.6)
        lo, hi = np.nanmin(t), np.nanmax(t)
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.6)
        ax.set_xlabel(f"true {label}", fontsize=8)
        ax.set_ylabel("predicted", fontsize=8)
        plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.02).set_label("predicted std", fontsize=6)
        np.savetxt(os.path.join(out, f"test_scatter_{name}.txt"), np.column_stack((t, pred, sd)),
                   header=f"true\tpredicted\tstd ({name}; log-std for log parameters)", fmt="%.6e", delimiter="\t")


def panel_sweep(ax, sweep_path, out, names=("twist.II", "a.II", "A.II", "c2", "s2", "z")):
    with open(sweep_path) as f:
        sweep = json.load(f)
    levels = np.array(sweep["levels"])
    cols = [levels]
    header = ["noise"]
    for name, color in zip(names, plt.cm.tab10.colors):
        for kind, style in (("network", "o-"), ("refined", "s--")):
            values = np.array([r[kind].get(name, np.nan) for r in sweep["results"]], dtype=float)
            if np.all(np.isnan(values)):
                continue
            ax.loglog(1 / levels, values, style, color=color, ms=3, lw=1,
                      label=f"{name}" if kind == "network" else None)
            cols.append(values)
            header.append(f"{name}_{kind}")
    ax.set_xlabel("SNR (signal std / noise std)", fontsize=8)
    ax.set_ylabel("median error (relative; deg; A)", fontsize=8)
    ax.legend(fontsize=6, ncol=2)
    np.savetxt(os.path.join(out, "noise_sweep.txt"), np.column_stack(cols), header="\t".join(header),
               fmt="%.6e", delimiter="\t")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--example", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--sweep")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    fig = plt.figure(figsize=(14, 10.5))
    grid = fig.add_gridspec(3, 4, height_ratios=[1, 0.8, 0.9])
    panel_example([fig.add_subplot(grid[0, i]) for i in range(4)], args.example, args.out)
    panel_parameters(fig.add_subplot(grid[1, :2]), args.example, args.out)
    if args.sweep:
        panel_sweep(fig.add_subplot(grid[1, 2:]), args.sweep, args.out)
    panel_scatter([fig.add_subplot(grid[2, i]) for i in range(4)], args.run, args.out)
    for label, ax in zip("abcdefghij", [a for a in fig.axes if a.get_label() != "<colorbar>"]):
        ax.text(-0.18, 1.04, f"({label})", transform=ax.transAxes, fontsize=10, fontweight="bold")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out, f"Figure_ML_fig1.{ext}"), dpi=200)
    print(f"wrote {args.out}/Figure_ML_fig1.pdf and the data files")


if __name__ == "__main__":
    main()
