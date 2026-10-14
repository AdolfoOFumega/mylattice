"""Neural-network inference of mylattice (docs/ml_inference.md):  mylattice-ml <command> CONFIG [options]
(equivalently python -m mylattice.ml). Needs PyTorch: pip install "mylattice[ml]"."""
import argparse
import json
import math
import os
import sys
import tempfile
import time

import numpy as np

try:
    import torch
except ImportError:                                   # pragma: no cover - depends on the environment
    sys.exit("mylattice-ml needs PyTorch: in the mylattice folder run  pip install \".[ml]\"  (GPU builds: https://pytorch.org)")


def _config(path):
    from .config import load_config
    return load_config(path)


DEFAULT_ARTIFACTS = {
    "strength_ramp": {"start": 0.3, "steps": 10000},
    "drift": {"max": 0.06},
    "white_noise": {"std": [0.02, 0.6], "lowpass_px": [0.0, 1.5]},
    "pink_noise": {"prob": 0.8, "std": [0.01, 0.5], "exponent": [1.0, 2.5]},
    "line_jitter": {"prob": 0.7, "std_px": [0.0, 0.6], "ar": [0.0, 0.9]},
    "line_gain": {"prob": 0.5, "std": [0.0, 0.15], "ar": [0.0, 0.9]},
    "line_offsets": {"prob": 0.9, "std": [0.0, 0.5], "ar": [0.0, 0.95]},
    "line_glitches": {"prob": 0.4, "count": [1, 40], "length_px": [5, 200], "amp": [1.0, 8.0]},
    "tip_change": {"prob": 0.15, "gain": [0.6, 1.4], "extra_blur": [0.0, 0.8]},
    "adsorbates": {"prob": 0.6, "count": [0, 8], "radius": [1.5, 6.0], "height": [-2.0, 6.0], "smear": [1.0, 4.0]},
    "vacancies": {"prob": 0.3, "count": [0, 10], "radius": [1.0, 2.5], "depth": [0.5, 2.0]},
    "inhomogeneity": {"prob": 0.5, "amp": [0.0, 0.3]},
    "plane": {"slope": [0.0, 3.0], "bow": [0.0, 1.0]},
    "render_blur": {"prob": 0.5, "sigma_px": [0.0, 0.6]},
    "quantize": {"prob": 0.7, "levels": 256, "clip_frac": [0.0, 0.01]},
}
DEFAULT_TRAIN = {"steps": 100000, "batch_size": 256, "lr": 1.0e-3, "min_lr": 1.0e-5, "weight_decay": 0.05,
                 "warmup_steps": 2000, "grad_clip": 1.0, "amp": "bf16", "ema_decay": 0.999,
                 "loss": {"beta": 0.5, "mse_warmup_steps": 3000, "aux_weight": 0.1},
                 "val": {"n": 8192, "every": 1000, "seed": 12345}, "checkpoint_every": 2000, "log_every": 200}


def cmd_init_config(args):
    """Write a config from a list of materials (database) plus optional stripes and superstructures."""
    import yaml
    from .config import ANGLE_PERIODS, MLConfig
    from .materials import get_material
    lattices = []
    for k, spec in enumerate(args.lattice):
        name, _, sup = spec.partition(":")              # e.g. "NbSe2" or "NbSe2:3x3" (adds a tied CDW)
        entry = get_material(name)
        lat = {"name": entry["name"], "material": entry["name"], "a": {"rel": args.rel}}
        if entry["lattice_type"] == "rectangular":
            lat["b"] = {"rel": args.rel}
        if k == 0:
            lat["angle"] = {"uniform": [0.0, ANGLE_PERIODS[entry["lattice_type"]]]}
            lat["amplitude"] = {"fixed": 1.0}
        else:
            lat["angle"] = {"relative_to": lattices[0]["name"], "uniform": [-90.0, 90.0]}
            lat["amplitude"] = {"log_uniform": [0.02, 5.0]}
        lattices.append(lat)
        if sup:
            lattices.append({"name": f"CDW_{entry['name']}", "tie": {"to": entry["name"], "superstructure": sup},
                             "amplitude": {"log_uniform": [0.01, 3.0]}})
    for k, rng in enumerate(args.stripe or []):
        low, high = (float(v) for v in rng.split("-"))
        lattices.append({"name": f"stripe{k + 1}" if len(args.stripe) > 1 else "stripe", "type": "stripe",
                         "a": {"log_uniform": [low, high]},
                         "angle": {"relative_to": lattices[0]["name"], "uniform": [0.0, 180.0]},
                         "amplitude": {"log_uniform": [0.01, 2.0]}})
    raw = {
        "name": args.name, "seed": 1, "device": "auto",
        "system": {"order": args.order, "reference": lattices[0]["name"], "lattices": lattices,
                   "coefficients": ({"model": "exponential", "beta": {"log_uniform": [0.05, 8.0]},
                                     "gamma": {"log_uniform": [0.05, 20.0]}}
                                    if args.coefficients == "exponential" else
                                    {"s": {n: {"log_uniform": [0.01, 3.0]} for n in range(2, args.order + 1)},
                                     "c": {n: {"log_uniform": [0.02, 30.0]} for n in range(2, args.order + 1)}}),
                   "transfer": {"kappa": 1.087, "z": {"uniform": [0.0, 5.0]}, "blur_sigma": {"fixed": 0.0}}},
        "image": {"pixels": args.pixels, "pixel_size": args.pixel_size, "fast_axis": "x", "bandlimit": True,
                  "preprocess": {"plane_order": 1, "line_level": "median", "clip_sigma": 5.0},
                  "fft": {"window": "circular", "alpha": 0.3, "pad": 1, "kmin": 0.10, "kmax": 4.5}},
        "artifacts": DEFAULT_ARTIFACTS, "model": {"preset": "base", "dropout": 0.1}, "train": DEFAULT_TRAIN,
        "storage": {"root": "${MYLATTICE_ML_ROOT}", "max_gb": 20, "max_files": 2000},
        "output": f"runs/{args.name}",
    }
    if args.image:
        raw["experiment"] = {"path": os.path.abspath(args.image), "colormap": args.colormap, "origin": "upper"}
        if args.scale_bar:
            raw["experiment"]["scale_bar"] = {"length_A": args.scale_bar}
        if args.scan_size:
            raw["experiment"]["scan_size"] = args.scan_size
    MLConfig(raw)                                         # validate
    with open(args.out, "w") as f:
        f.write(f"# Generated by `python -m mylattice.ml init-config`: review the priors before training.\n")
        yaml.safe_dump(raw, f, sort_keys=False, default_flow_style=None)
    print(f"wrote {args.out}; check it with: python -m mylattice.ml check-config {args.out}")


def network_widths(report, raw, k=3.0, rel_bounds=(0.002, 0.05), angle_bounds=(0.1, 5.0)):
    """
    Geometry windows of the step-2 config from the step-1 network posterior (report.json of `infer`): k sigma of
    every lattice constant (relative) and angle (degrees), clipped to the given bounds. Returns
    {lattice name: {"a": rel, "b": rel, "angle": deg}}.
    """
    if "network" not in report:
        raise ValueError("this result has no network posterior (it comes from a refinement such as `mylattice fit`): "
                         "use `condition --widths fixed`")
    net = report["network"]
    scalar, angles = net["scalar"], net["angle"]
    reference = raw["system"]["reference"]
    out = {}
    for lat in raw["system"]["lattices"]:
        if lat.get("tie") is not None:
            continue
        name = lat["name"]
        w = {}
        for key in ("a", "b"):
            entry = scalar.get(f"{key}.{name}")
            if entry:
                sigma = 0.5 * (entry["high68"] - entry["low68"]) / abs(entry["value"])
                w[key] = float(np.clip(k * sigma, *rel_bounds))
        entry = angles.get(f"theta.{name}" if name == reference else f"dtheta.{name}")
        if entry:
            w["angle"] = float(np.clip(k * entry["std"], *angle_bounds))
        out[name] = w
    return out


def condition_config(raw, fit, rel_a=0.005, angle=0.3, steps=20000, name=None, reference=None, widths=None):
    """
    Step-2 config of the two-step protocol: the geometry (lattice constants and angles of every untied lattice)
    pinned around a step-1 result (fit.json of `infer`, normally the network estimate) to +-rel_a and +-angle
    degrees, or per lattice to `widths` (see network_widths); the amplitudes, coefficients and decay kept free with
    their original priors, and a shorter training. The network trained on it spends its capacity on the
    amplitudes; peak positions are known.

    raw : dict of the step-1 YAML config; fit : dict (fit.json). Returns the new raw dict.
    """
    import copy
    from .config import ANGLE_PERIODS
    new = copy.deepcopy(raw)
    lattices = new["system"]["lattices"]
    fitted = fit["lattices"]

    def near(value, period, center):
        """value + k * period closest to center (rotations by the lattice period are symmetries)."""
        return value + period * round((center - value) / period)

    for lat in lattices:
        if lat.get("tie") is not None:
            continue
        f = fitted[lat["name"]]
        w = (widths or {}).get(lat["name"], {})
        lattice_type = lat.get("type") or f.get("type")
        ra = w.get("a", rel_a)
        lat["a"] = {"log_uniform": [f["a"] * (1 - ra), f["a"] * (1 + ra)]}
        if "b" in lat or lattice_type == "rectangular":
            b, rb = f.get("b", f["a"]), w.get("b", ra)
            lat["b"] = {"log_uniform": [b * (1 - rb), b * (1 + rb)]}
        old = lat["angle"]
        low, high = old["uniform"]
        value = f["angle"] - fitted[old["relative_to"]]["angle"] if "relative_to" in old else f["angle"]
        value = near(value, ANGLE_PERIODS[lattice_type], 0.5 * (low + high))
        da = w.get("angle", angle)
        lat["angle"] = {**{k: v for k, v in old.items() if k != "uniform"}, "uniform": [value - da, value + da]}
    new["name"] = name or f"{raw['name']}_cond"
    new["output"] = f"runs/{new['name']}"
    train = new.setdefault("train", {})
    train.update(steps=steps, warmup_steps=min(train.get("warmup_steps", 2000), max(100, steps // 20)))
    if "strength_ramp" in new.get("artifacts", {}):
        new["artifacts"]["strength_ramp"]["steps"] = min(new["artifacts"]["strength_ramp"]["steps"], steps // 10)
    new["reference_fit"] = {k: v for k, v in (reference or fit).items()
                            if k in ("lattices", "s", "c", "z", "blur_sigma", "beta", "gamma", "coefficient_model",
                                     "cross_weights")}
    return new


def cmd_condition(args):
    import yaml
    from .config import MLConfig
    with open(args.base or args.config) as f:
        raw = yaml.safe_load(f)
    with open(args.fit) as f:
        fit = json.load(f)
    reference = None
    if args.reference:
        with open(args.reference) as f:
            reference = json.load(f)
    if args.override:
        # lattices known from other measurements: their centre and window replace the step-1 estimate
        with open(args.override) as f:
            override = json.load(f)
        for name, entry in override.get("lattices", {}).items():
            target = fit["lattices"].setdefault(name, {})
            target.update({k: v for k, v in entry.items() if k in ("a", "b", "angle")})
            if "relative_to" in entry:            # e.g. HOPG at a known ratio and twist from the step-1 TaSe2
                parent = fit["lattices"][entry["relative_to"]]
                if "ratio" in entry:
                    target["a"] = entry["ratio"] * parent["a"]
                if "twist" in entry:
                    target["angle"] = parent["angle"] + entry["twist"]
            print(f"override {name}: a {target.get('a')}, angle {target.get('angle')}")
    widths = None
    if args.widths == "network":
        path = args.report or os.path.join(os.path.dirname(os.path.abspath(args.fit)), "report.json")
        with open(path) as f:
            widths = network_widths(json.load(f), raw, k=args.k_sigma)
        print("geometry windows (3 sigma of the step-1 network, clipped):", json.dumps(widths))
    if args.override:
        widths = widths or {}
        for name, entry in override.get("lattices", {}).items():
            widths[name] = {**widths.get(name, {}), **entry.get("window", {})}
        print("windows after the override:", json.dumps(widths))
    new = condition_config(raw, fit, rel_a=args.rel_a, angle=args.angle, steps=args.steps, name=args.name,
                           reference=reference, widths=widths)
    MLConfig(new)                                         # validate
    with open(args.out, "w") as f:
        windows = (f"{args.k_sigma:g} sigma of the step-1 network (per lattice: see the priors below)"
                   if widths else f"+-{args.rel_a:g} (lattice constants) and +-{args.angle:g} deg (angles)")
        f.write(f"# Step 2 of the two-step protocol (`python -m mylattice.ml condition`): the geometry of\n"
                f"# {args.fit}\n# pinned to {windows};\n# amplitudes, coefficients and decay free. "
                f"Derived from {args.config}.\n")
        yaml.safe_dump(new, f, sort_keys=False, default_flow_style=None)
    print(f"wrote {args.out}")


def cmd_check_config(args):
    from .generator import SyntheticGenerator
    config = _config(args.config)
    gen = SyntheticGenerator(config, "cpu")
    ps = gen.pspace
    print(f"config {config.name}: {len(config.system.lattices)} lattices, order {config.system.order}, "
          f"{gen.structure.n_keys} harmonic keys ({gen.spectrum.n_keys} Hermitian pairs), "
          f"fingerprint {gen.fingerprint}")
    print(f"grid {gen.grid}: {gen.grid.size:.1f} A, Nyquist {gen.grid.nyquist:.2f} 1/A; "
          f"FFT input {gen.pre.fft.shape}")
    print("free scalars:")
    for name, prior, _, _ in ps.scalars:
        print(f"  {name:14s} {prior.to_dict()}")
    print("angle targets:", ", ".join(f"{n} (period {p:g})" for n, p, _, _ in ps.angles))
    print("aux targets:", ", ".join(ps.aux) or "-")
    print(f"storage root: {config.storage_root}")
    if config.reference_fit:
        ref = ps.from_dict(config.reference_fit)
        problems = ps.check_prior(ref)
        print("reference fit inside the priors" if not problems else "reference fit at/outside the priors:")
        for p in problems:
            print("  ", p)
        print("reference fit derived quantities:")
        for k, v in ps.derived(ref).items():
            print(f"  {k:24s} {float(v[0]):.4f}")


def cmd_generate(args):
    from .generator import SyntheticGenerator, save_recipe
    from .evaluate import SPLIT_SEEDS
    from .train import recipe_path
    config = _config(args.config)
    gen = SyntheticGenerator(config, args.device or "cpu")
    seed = args.seed if args.seed is not None else SPLIT_SEEDS.get(args.split, 99)
    params = None
    if args.reference:
        from .infer import reference_init
        ref = reference_init(gen.pspace, config)
        g = torch.Generator().manual_seed(seed)
        params = {k: v.repeat(args.n, *([1] * (v.dim() - 1))) for k, v in ref.items()}
        params["frac"] = torch.rand(args.n, gen.pspace.L, 2, generator=g, dtype=torch.float64)
        sampled = gen.pspace.sample(args.n, g)
        params["drift"] = sampled["drift"]
    recipe = gen.make_recipe(args.n, seed, params=params)
    path = args.out or recipe_path(config, args.split)
    save_recipe(recipe, path, storage=config.storage)
    print(f"wrote {path}: {args.n} samples, seed {seed}")


def cmd_train(args):
    from .train import train
    config = _config(args.config)
    train(config, seed=args.seed, steps=args.steps, device=args.device, resume=not args.no_resume,
          batch_size=args.batch_size, time_limit=args.time_limit, val_n=args.val_n,
          log=lambda m: print(m, flush=True))


def cmd_evaluate(args):
    from .evaluate import evaluate
    from .train import run_dir
    config = _config(args.config)
    checkpoint = args.checkpoint or os.path.join(run_dir(config, args.seed), "best.pt")
    evaluate(checkpoint, split=args.split, n=args.n, device=args.device, out_dir=args.out,
             log=lambda m: print(m, flush=True))


def cmd_benchmark_refine(args):
    from .refine_benchmark import benchmark_refinement
    from .train import run_dir
    config = _config(args.config)
    checkpoint = args.checkpoint or os.path.join(run_dir(config), "best.pt")
    if not os.path.exists(checkpoint):
        raise FileNotFoundError(f"no trained network at {checkpoint}: train it first (or give --checkpoint)")
    benchmark_refinement(checkpoint, images_config=args.images_from, split=args.split, n_recipe=args.n_recipe,
                         start=args.start, count=args.count, iterations=args.iterations,
                         prior_weight=args.prior_weight, twins=not args.no_twins, out=args.out,
                         log=lambda m: print(m, flush=True))


def cmd_calibrate_refine(args):
    from .refine_benchmark import calibrate_refinement
    calibrate_refinement(args.bundles, out=args.out, log=lambda m: print(m, flush=True))


def cmd_smoke(args):
    """GPU self-test: parity with the CPU float64 engine, timings, a short training run."""
    import yaml
    from .config import MLConfig
    from .generator import SyntheticGenerator
    from .train import build_model, train, select_device
    config = _config(args.config)
    device = select_device(args.device)
    print(f"torch {torch.__version__}, device {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)
    gen = SyntheticGenerator(config, device)
    cpu = SyntheticGenerator(config, "cpu")
    g = torch.Generator().manual_seed(0)
    params = gen.pspace.sample(16, g)
    fwd_cpu = cpu.pspace.to_forward(params, cpu.spectrum)
    ref = cpu.spectrum(fwd_cpu, cpu.grid, bandlimit=cpu.bandlimit, normalize=None, out_dtype=torch.float64)
    fwd = gen.pspace.to_forward({k: v.to(device) for k, v in params.items()}, gen.spectrum)
    img = gen.spectrum(fwd, gen.grid, bandlimit=gen.bandlimit, normalize=None, out_dtype=torch.float32).cpu()
    err = float((img.double() - ref).abs().max() / (ref.amax() - ref.amin()))
    print(f"parity {device} float32 vs cpu float64: max rel err {err:.2e}", flush=True)

    B = config.train.get("batch_size", 256)
    gdev = torch.Generator(device=device).manual_seed(1)

    def timed(fn, reps=5):
        fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) / reps

    sample = gen.pspace.sample(B, gdev)
    t_sim = timed(lambda: gen.render_clean(sample))
    t_batch = timed(lambda: gen.batch(B, gdev))
    model = build_model(config, gen.pspace).to(device)
    batch = gen.batch(B, gdev)
    amp = torch.bfloat16 if device.type == "cuda" else None

    def step():
        with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
            out = model(batch["real"], batch["fft"])
        (out["mu"].float().pow(2).mean() + out["angle"].float().pow(2).mean()).backward()

    while True:
        try:
            t_net = timed(step, reps=3)
            break
        except torch.OutOfMemoryError:
            if B <= 8:
                raise
            B //= 2
            batch = {k: (v[:B] if torch.is_tensor(v) else v) for k, v in batch.items()}
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            print(f"out of memory: network timing with batch {B}", flush=True)
    print(f"batch {B}: simulator {1e3 * t_sim:.1f} ms, full batch (artifacts + preprocessing) "
          f"{1e3 * t_batch:.1f} ms, network fwd+bwd {1e3 * t_net:.1f} ms -> ~{B / (t_batch * B / len(sample['a']) + t_net):.0f} img/s",
          flush=True)
    if device.type == "cuda":
        print(f"peak memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)
    if args.steps:
        raw = dict(config.raw)
        tmp = tempfile.mkdtemp(prefix="mylattice_smoke_")
        raw["storage"] = {"root": tmp, "max_gb": 5, "max_files": 100}
        raw["output"] = "runs/smoke"
        raw["train"] = dict(raw.get("train", {}), steps=args.steps, log_every=50, val={"n": 512, "every": args.steps},
                            checkpoint_every=args.steps)
        train(MLConfig(raw, path=config.path), device=device, log=lambda m: print(m, flush=True))
        print(f"smoke training ok ({tmp})", flush=True)


def cmd_prior_check(args):
    """Figure of synthetic training samples next to the experimental image."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .generator import SyntheticGenerator
    from .io import experiment_image, to_grid
    config = _config(args.config)
    gen = SyntheticGenerator(config, "cpu")
    batch = gen.batch(args.n, torch.Generator().manual_seed(args.seed))
    panels = [(batch["real"][i, 0], batch["fft"][i, 0], f"sample {i}") for i in range(args.n)]
    if config.experiment.get("path") or args.image:
        exp = to_grid(experiment_image(config, args.image), gen.grid)
        real, fft = gen.pre(torch.tensor(exp[None].copy(), dtype=torch.float32))
        panels = [(real[0, 0], fft[0, 0], "experiment")] + panels
    fig, axes = plt.subplots(2, len(panels), figsize=(2.8 * len(panels), 6), squeeze=False)
    for j, (r, f, title) in enumerate(panels):
        axes[0, j].imshow(r, origin="lower", cmap="Blues_r")
        axes[0, j].set_title(title, fontsize=9)
        from .preprocess import full_plane
        axes[1, j].imshow(full_plane(f.numpy(), gen.pre.fft.kx)[0], origin="lower", cmap="inferno", vmin=-1, vmax=6)
        for ax in axes[:, j]:
            ax.axis("off")
    fig.tight_layout()
    out = args.out or "prior_check.png"
    fig.savefig(out, dpi=80)
    print(f"wrote {out}")


def cmd_bench_refine(args):
    from .benchmark import refine_convergence
    config = _config(args.config)
    from .params import ParameterSpace
    ps = ParameterSpace(config.system, drift_max=(config.artifacts.get("drift") or {}).get("max", 0.0))
    if args.truth:
        with open(args.truth) as f:
            truth = ps.from_dict(json.load(f))
    else:
        from .infer import reference_init
        truth = reference_init(ps, config)
    refine_convergence(config, truth, n=args.n, iterations=args.iterations, strength=args.strength,
                       seed=args.seed, out_dir=args.out, log=lambda m: print(m, flush=True))


def cmd_synth(args):
    """A synthetic measurement of known parameters (reference fit or --truth) for inference tests."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .benchmark import synthetic_measurement
    from .infer import reference_init
    from .params import ParameterSpace
    config = _config(args.config)
    ps = ParameterSpace(config.system, drift_max=(config.artifacts.get("drift") or {}).get("max", 0.0))
    if args.truth:
        with open(args.truth) as f:
            truth = ps.from_dict(json.load(f))
    else:
        truth = reference_init(ps, config)
    if args.z is not None:
        truth["z"] = torch.tensor([args.z], dtype=torch.float64)
    image, true, grid = synthetic_measurement(config, truth, seed=args.seed, noise=args.noise,
                                              strength=args.strength, clean=args.clean,
                                              keep_registry=args.keep_registry)
    os.makedirs(args.out, exist_ok=True)
    np.savez_compressed(os.path.join(args.out, "measurement.npz"), data=image.astype(np.float32), dx=grid.dx)
    record = ps.to_dict(true)
    record["grid"] = {"pixels": grid.n, "pixel_size": grid.dx}
    record["settings"] = {"seed": args.seed, "noise": args.noise, "strength": args.strength, "clean": args.clean}
    with open(os.path.join(args.out, "truth.json"), "w") as f:
        json.dump(record, f, indent=1)
    from .preprocess import Preprocessor
    pre = Preprocessor(config.image, grid)
    real, fft = pre(torch.tensor(image[None], dtype=torch.float32))
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    L = grid.size / 2
    axes[0].imshow(real[0, 0], origin="lower", cmap="Blues_r", extent=[-L, L, -L, L])
    from .preprocess import full_plane
    full, kx_full = full_plane(fft[0, 0].numpy(), pre.fft.kx)
    axes[1].imshow(full, origin="lower", cmap="inferno", vmin=-1, vmax=6, aspect="equal",
                   extent=[kx_full[0], kx_full[-1], pre.fft.ky[0], pre.fft.ky[-1]])
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "measurement.png"), dpi=90)
    print(f"wrote {args.out}/measurement.npz and truth.json ({grid}, z = {float(true['z'][0]):.2f} A)")


def cmd_noise_sweep(args):
    from .benchmark import noise_sweep
    from .infer import reference_init
    from .params import ParameterSpace
    from .train import run_dir
    config = _config(args.config)
    ps = ParameterSpace(config.system, drift_max=(config.artifacts.get("drift") or {}).get("max", 0.0))
    truth = reference_init(ps, config)
    if args.z is not None:
        truth["z"] = torch.tensor([args.z], dtype=torch.float64)
    checkpoints = args.checkpoint or [os.path.join(run_dir(config), "best.pt")]
    noise_sweep(config, checkpoints, truth, args.levels, n=args.n, refine_n=args.refine_n,
                iterations=args.iterations, device=args.device, out_dir=args.out, log=lambda m: print(m, flush=True))


def cmd_refine(args):
    from .infer import run_inference
    run_inference(args, use_network=False)


def cmd_infer(args):
    from .infer import run_inference
    run_inference(args, use_network=True)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="mylattice-ml", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("init-config", help="write a config from database materials (+ stripes, superstructures)")
    p.add_argument("--name", required=True)
    p.add_argument("--lattice", action="append", required=True,
                   help="material of the database, first = reference; 'NbSe2:3x3' adds a tied CDW")
    p.add_argument("--stripe", action="append", help="stripe period range in Angstrom, e.g. 15-45")
    p.add_argument("--order", type=int, default=3)
    p.add_argument("--coefficients", choices=["exponential", "free"], default="exponential",
                   help="weights of the orders: 'exponential' = beta and gamma (the model of the paper, default), "
                        "'free' = independent s_n, c_n per order (earlier versions)")
    p.add_argument("--rel", type=float, default=0.15, help="relative width of the lattice-constant priors")
    p.add_argument("--pixels", type=int, default=256)
    p.add_argument("--pixel-size", type=float, default=0.5, help="Angstrom per pixel of the training images")
    p.add_argument("--image")
    p.add_argument("--colormap", default="luminance")
    p.add_argument("--scale-bar", type=float, help="length of a burned-in scale bar (Angstrom)")
    p.add_argument("--scan-size", type=float, help="width of the image (Angstrom)")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_init_config)

    p = sub.add_parser("check-config", help="priors, harmonic structure, reference fit")
    p.add_argument("config")
    p.set_defaults(func=cmd_check_config)

    p = sub.add_parser("condition", help="step-2 config: geometry pinned near a step-1 fit, amplitudes free")
    p.add_argument("config", help="step-1 config")
    p.add_argument("--fit", required=True, help="fit.json of the step-1 inference or refinement")
    p.add_argument("--widths", choices=["network", "fixed"], default="network",
                   help="geometry windows: k sigma of the step-1 network posterior (report.json next to --fit or "
                        "--report), or the fixed --rel-a / --angle")
    p.add_argument("--report", help="report.json of the step-1 inference (default: next to --fit)")
    p.add_argument("--override", help="JSON {lattices: {name: {a, angle | relative_to, ratio, twist; window: {a "
                                      "(relative), angle (deg)}}}} of lattices known from other measurements "
                                      "(replace the step-1 estimate)")
    p.add_argument("--base", help="config the step-2 config is derived from (default: the step-1 config), "
                                  "e.g. the same system at a higher order")
    p.add_argument("--k-sigma", type=float, default=3.0)
    p.add_argument("--rel-a", type=float, default=0.005, help="relative half width of the lattice-constant priors")
    p.add_argument("--angle", type=float, default=0.3, help="half width of the angle priors (degrees)")
    p.add_argument("--steps", type=int, default=20000, help="training steps of the step-2 network")
    p.add_argument("--name", help="config name (default: <step-1 name>_cond)")
    p.add_argument("--reference", help="fit.json used as reference_fit (default: the step-1 fit)")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_condition)

    p = sub.add_parser("generate", help="write a fixed recipe set")
    p.add_argument("config")
    p.add_argument("--split", default="test")
    p.add_argument("--n", type=int, default=4096)
    p.add_argument("--seed", type=int)
    p.add_argument("--reference", action="store_true",
                   help="all samples at the reference fit (random registry and drift): recovery benchmark")
    p.add_argument("--out")
    p.add_argument("--device")
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("train", help="train the network")
    p.add_argument("config")
    p.add_argument("--seed", type=int)
    p.add_argument("--steps", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--device")
    p.add_argument("--val-n", type=int)
    p.add_argument("--time-limit", type=float, help="minutes; stop cleanly (resume later)")
    p.add_argument("--no-resume", action="store_true")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("evaluate", help="benchmark a trained network on a recipe set")
    p.add_argument("config")
    p.add_argument("--checkpoint")
    p.add_argument("--seed", type=int)
    p.add_argument("--split", default="test")
    p.add_argument("--n", type=int, default=4096)
    p.add_argument("--device")
    p.add_argument("--out")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("benchmark-refine",
                       help="network + refinement (as `infer`) on synthetic test images: errors and uncertainties")
    p.add_argument("config")
    p.add_argument("--checkpoint", help="best.pt of the network (default: runs/<name>/best.pt of the config)")
    p.add_argument("--images-from", help="config whose test images are used (default: CONFIG), e.g. a step-2 "
                                         "config to compare with its network on the same images")
    p.add_argument("--split", default="test")
    p.add_argument("--n-recipe", type=int, default=8192, help="size of the recipe the images are taken from")
    p.add_argument("--start", type=int, default=0, help="first image (bundles: 0, 32, 64, ...)")
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--iterations", type=int, default=600)
    p.add_argument("--prior-weight", type=float, default=100.0)
    p.add_argument("--no-twins", action="store_true")
    p.add_argument("--out", required=True, help="output .npz")
    p.set_defaults(func=cmd_benchmark_refine)

    p = sub.add_parser("calibrate-refine",
                       help="combine benchmark-refine bundles: median errors and calibration of the uncertainties")
    p.add_argument("bundles", nargs="+")
    p.add_argument("--out", help="refine_calibration.json (put it next to best.pt: `infer` then reports "
                                 "calibrated 68 %% intervals)")
    p.set_defaults(func=cmd_calibrate_refine)

    p = sub.add_parser("smoke", help="self-test on a (GPU) node")
    p.add_argument("config")
    p.add_argument("--device")
    p.add_argument("--steps", type=int, default=300)
    p.set_defaults(func=cmd_smoke)

    p = sub.add_parser("prior-check", help="synthetic samples next to the experiment")
    p.add_argument("config")
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--image")
    p.add_argument("--out")
    p.set_defaults(func=cmd_prior_check)

    p = sub.add_parser("bench-refine", help="refinement convergence from perturbed starts (synthetic)")
    p.add_argument("config")
    p.add_argument("--truth", help="fit.json used as ground truth (default: the reference fit)")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--iterations", type=int, default=400)
    p.add_argument("--strength", type=float, default=0.6, help="artifact strength")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="bench_refine")
    p.set_defaults(func=cmd_bench_refine)

    p = sub.add_parser("synth", help="synthetic measurement of known parameters (for inference tests)")
    p.add_argument("config")
    p.add_argument("--truth", help="parameters (fit.json format); default: the reference fit")
    p.add_argument("--z", type=float, help="override the vacuum-decay distance of the truth")
    p.add_argument("--noise", type=float, help="fixed white-noise level (clean-image std units)")
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--clean", action="store_true")
    p.add_argument("--keep-registry", action="store_true",
                   help="keep the registry and scan drift of --truth instead of drawing random ones")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="synthetic")
    p.set_defaults(func=cmd_synth)

    p = sub.add_parser("noise-sweep", help="network (+ refinement) errors vs noise level at the reference fit")
    p.add_argument("config")
    p.add_argument("--checkpoint", nargs="*")
    p.add_argument("--levels", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.4, 0.8, 1.6])
    p.add_argument("--z", type=float)
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--refine-n", type=int, default=10)
    p.add_argument("--iterations", type=int, default=300)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="noise_sweep")
    p.set_defaults(func=cmd_noise_sweep)

    for name, func, helptext in (("refine", cmd_refine, "fit an experimental image starting from a manual fit"),
                                 ("infer", cmd_infer, "NN prediction (+ refinement) of an experimental image")):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("config")
        p.add_argument("--image")
        p.add_argument("--checkpoint", nargs="*", help="best.pt of one or more runs (ensemble)")
        p.add_argument("--init", default="reference",
                       help="refine: reference (manual fit) or a fit.json; infer: a fit.json to start the refinement "
                            "from instead of the network estimate (the network still gives the prior)")
        p.add_argument("--truth", help="true parameters (truth.json of `synth`): report the errors")
        p.add_argument("--no-refine", action="store_true")
        p.add_argument("--no-registry-polish", action="store_true",
                       help="with --no-refine: keep the closed-form registry (no translation-only optimization)")
        p.add_argument("--no-twins", action="store_true", help="do not try the moire-twin solutions")
        p.add_argument("--no-prior", action="store_true", help="refine without the network prior")
        p.add_argument("--prior-weight", type=float, default=100.0,
                       help="weight of the network prior on A, s_n, c_n, z against the per-pixel likelihood")
        p.add_argument("--iterations", type=int, default=600)
        p.add_argument("--out", default="inference")
        p.add_argument("--device", default="cpu")
        p.set_defaults(func=func)

    parser.add_argument("--debug", action="store_true", help="show the full Python traceback of errors")
    args = parser.parse_args(argv)
    if args.debug:
        args.func(args)
        return
    try:
        args.func(args)
    except (FileNotFoundError, ValueError, KeyError) as err:
        message = err.args[0] if isinstance(err, KeyError) and err.args else err
        sys.exit(f"error: {message}\n(run with --debug for the full traceback)")


if __name__ == "__main__":
    main()
