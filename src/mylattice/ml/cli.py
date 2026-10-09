"""Command line of mylattice.ml:  python -m mylattice.ml <command> CONFIG [options]."""
import argparse
import json
import math
import os
import sys
import tempfile
import time

import numpy as np
import torch


def _config(path):
    from .config import load_config
    return load_config(path)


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
        ref = gen.pspace.from_dict(config.reference_fit)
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
        axes[1, j].imshow(f, origin="lower", cmap="inferno", vmin=-1, vmax=6)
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
                                              strength=args.strength, clean=args.clean)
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
    axes[1].imshow(fft[0, 0], origin="lower", cmap="inferno", vmin=-1, vmax=6, aspect="equal",
                   extent=[pre.fft.kx[0], pre.fft.kx[-1], pre.fft.ky[0], pre.fft.ky[-1]])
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
    parser = argparse.ArgumentParser(prog="python -m mylattice.ml", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("check-config", help="priors, harmonic structure, reference fit")
    p.add_argument("config")
    p.set_defaults(func=cmd_check_config)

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
        p.add_argument("--init", default="reference", help="reference (manual fit) or a fit.json")
        p.add_argument("--truth", help="true parameters (truth.json of `synth`): report the errors")
        p.add_argument("--no-refine", action="store_true")
        p.add_argument("--iterations", type=int, default=600)
        p.add_argument("--out", default="inference")
        p.add_argument("--device", default="cpu")
        p.set_defaults(func=func)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
