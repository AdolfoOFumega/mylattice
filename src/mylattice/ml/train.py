"""Training of the parameter network on synthetic data generated on the fly."""
import copy
import csv
import math
import os
import time

import torch
import yaml

from .generator import SyntheticGenerator, check_storage, load_recipe, save_recipe
from .losses import gaussian_nll, total_loss, von_mises_nll
from .models import TwoBranchNet, count_parameters


def select_device(device="auto"):
    if device in (None, "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def amp_dtype_for(device, preference="bf16"):
    """Autocast dtype: bf16 where supported natively (Ampere+), fp16 otherwise, None on CPU."""
    if device.type != "cuda" or preference in (None, "none", False):
        return None
    if preference == "bf16":
        try:
            native = torch.cuda.is_bf16_supported(including_emulation=False)
        except TypeError:
            native = torch.cuda.get_device_capability(device)[0] >= 8
        return torch.bfloat16 if native else torch.float16
    return torch.float16


def run_dir(config, seed=None):
    out = config.resolve(config.output)
    return f"{out}_s{seed}" if seed is not None else out


def recipe_path(config, split):
    return config.resolve(os.path.join("data", "sets", config.name, f"{split}.pt"))


def get_recipe(config, generator, split, n, seed, log=print):
    """Load the recipe of a fixed set, or create and save it."""
    path = recipe_path(config, split)
    if os.path.exists(path):
        recipe = load_recipe(path)
        if recipe["fingerprint"] == generator.fingerprint and recipe["n"] >= n:
            return recipe
        log(f"recipe {path} does not match (n or structure); regenerating")
    recipe = generator.make_recipe(n, seed)
    save_recipe(recipe, path, storage=config.storage)
    log(f"wrote recipe {path} ({n} samples)")
    return recipe


class FixedSet:
    """Images of a recipe kept on the device (fp16) with their targets."""

    def __init__(self, generator, recipe, n=None):
        images, info = generator.recipe_images(recipe)
        n = n or recipe["n"]
        self.images = images[:n].to(generator.device)
        self.params = {k: v[:n] for k, v in recipe["params"].items()}
        self.targets = {k: v.to(generator.device) for k, v in generator.pspace.encode(self.params).items()}
        self.info = {k: v[:n] for k, v in info.items()}
        self.n = n

    def batches(self, size):
        for start in range(0, self.n, size):
            sl = slice(start, start + size)
            yield sl, self.images[sl].float(), {k: v[sl] for k, v in self.targets.items()}


@torch.no_grad()
def predict(model, generator, images, batch_size=128, amp_dtype=None):
    """Network outputs for raw images (N, n, n) (concatenated over batches, float32 on CPU)."""
    model.eval()
    outs = []
    for start in range(0, images.shape[0], batch_size):
        real, fft = generator.pre(images[start:start + batch_size].float().to(generator.device))
        with torch.autocast(generator.device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(real, fft)
        outs.append({k: v.float().cpu() for k, v in out.items()})
    return {k: torch.cat([o[k] for o in outs]) for k in outs[0]}


def validation_metrics(out, targets, pspace):
    """Validation NLL and per-target errors (scalars in prior std units, angles in degrees)."""
    t_scalar, t_angle = targets["scalar"].cpu(), targets["angle"].cpu()
    nll_scalar = gaussian_nll(out["mu"], out["logvar"], t_scalar)
    nll_angle = von_mises_nll(out["angle"], out["kappa"], t_angle)
    metrics = {"val_nll": float(nll_scalar.sum() + nll_angle.sum())}
    for j, name in enumerate(pspace.scalar_names):
        metrics[f"mae.{name}"] = float((out["mu"][:, j] - t_scalar[:, j]).abs().mean())
    periods = pspace.angle_periods()
    for j, name in enumerate(pspace.angle_names):
        psi = torch.atan2(out["angle"][:, j, 1], out["angle"][:, j, 0])
        err = torch.remainder(psi - t_angle[:, j] + math.pi, 2 * math.pi) - math.pi
        metrics[f"deg.{name}"] = float((err.abs() * periods[j] / (2 * math.pi)).median())
    return metrics


def calibration_factors(out, targets):
    """Post-hoc scaling of the predicted uncertainties (RMS of the normalized errors)."""
    t_scalar, t_angle = targets["scalar"].cpu(), targets["angle"].cpu()
    z = (out["mu"] - t_scalar) * torch.exp(-0.5 * out["logvar"])
    scalar = torch.sqrt((z ** 2).mean(dim=0))
    psi = torch.atan2(out["angle"][..., 1], out["angle"][..., 0])
    err = torch.remainder(psi - t_angle + math.pi, 2 * math.pi) - math.pi
    angle = torch.sqrt((out["kappa"] * err ** 2).mean(dim=0))
    return {"scalar": scalar, "angle": angle}


def build_model(config, pspace):
    return TwoBranchNet(pspace.n_scalar, pspace.n_angle, pspace.n_aux, preset=config.model.get("preset", "base"),
                        dropout=float(config.model.get("dropout", 0.1)))


def save_checkpoint(path, state, storage=None):
    if storage is not None and not os.path.exists(path):
        check_storage(storage, os.path.dirname(path), new_files=1)
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_model(path, device="cpu"):
    """Model (EMA weights), config and generator of a best.pt / last.pt checkpoint."""
    from .config import MLConfig
    state = torch.load(path, map_location="cpu", weights_only=False)
    config = MLConfig(state["config"], path=state.get("config_path"))
    generator = SyntheticGenerator(config, device)
    if state["fingerprint"] != generator.fingerprint:
        raise ValueError("checkpoint was trained for a different harmonic structure")
    model = build_model(config, generator.pspace)
    model.load_state_dict(state["ema"] if "ema" in state else state["model"])
    model.to(generator.device).eval()
    return model, config, generator, state


def train(config, seed=None, steps=None, device=None, resume=True, batch_size=None, time_limit=None,
          val_n=None, log=print):
    """
    Train the network of a config. Writes config.yaml, metrics.csv, best.pt and last.pt
    to the run directory (config.output, `_s<seed>` appended for ensemble members).
    """
    tcfg = config.train
    seed = config.seed if seed is None else seed
    device = select_device(device or config.device)
    steps = int(steps or tcfg.get("steps", 100000))
    batch_size = int(batch_size or tcfg.get("batch_size", 256))
    out_dir = run_dir(config, seed if seed != config.seed else None)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(config.raw, f, sort_keys=False)

    torch.manual_seed(seed)
    generator = SyntheticGenerator(config, device)
    pspace = generator.pspace
    model = build_model(config, pspace).to(device)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    log(f"device {device}, model {count_parameters(model) / 1e6:.2f} M parameters, "
        f"{generator.spectrum.n_keys} harmonic pairs, targets {pspace.n_scalar} scalars + {pspace.n_angle} angles")

    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (decay if p.ndim >= 2 else no_decay).append(p)
    lr = float(tcfg.get("lr", 1e-3))
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": float(tcfg.get("weight_decay", 0.05))},
                                   {"params": no_decay, "weight_decay": 0.0}], lr=lr)
    warmup = int(tcfg.get("warmup_steps", 2000))
    min_ratio = float(tcfg.get("min_lr", 1e-5)) / lr

    def schedule(step):
        if step < warmup:
            return (step + 1) / warmup
        t = (step - warmup) / max(1, steps - warmup)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    amp_dtype = amp_dtype_for(device, tcfg.get("amp", "bf16"))
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)

    loss_cfg = tcfg.get("loss", {})
    beta = float(loss_cfg.get("beta", 0.5))
    warmup_mse = int(loss_cfg.get("mse_warmup_steps", 3000))
    aux_weight = float(loss_cfg.get("aux_weight", 0.1))
    ema_decay = float(tcfg.get("ema_decay", 0.999))
    val_cfg = tcfg.get("val", {})
    val_every = int(val_cfg.get("every", 1000))
    ckpt_every = int(tcfg.get("checkpoint_every", 2000))
    log_every = int(tcfg.get("log_every", 100))
    grad_clip = float(tcfg.get("grad_clip", 1.0))

    val_n = int(val_n or val_cfg.get("n", 8192))
    recipe = get_recipe(config, generator, "val", val_n, int(val_cfg.get("seed", 12345)), log=log)
    val = FixedSet(generator, recipe, n=val_n)

    start, best = 0, float("inf")
    last_path = os.path.join(out_dir, "last.pt")
    best_path = os.path.join(out_dir, "best.pt")
    if resume and os.path.exists(last_path):
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start, best = state["step"], state["best"]
        log(f"resumed from {last_path} at step {start}")
    gen = torch.Generator(device=device).manual_seed(seed * 7919 + start)

    def state_dict(step):
        return {"model": model.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "step": step, "best": best, "config": config.raw,
                "config_path": config.path, "fingerprint": generator.fingerprint, "seed": seed}

    metrics_path = os.path.join(out_dir, "metrics.csv")
    writer, metrics_file = None, None
    t0, seen, clock = time.time(), 0, time.time()
    step = start
    for step in range(start, steps):
        model.train()
        batch = generator.batch(batch_size, gen, strength=generator.artifacts.strength(step))
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(batch["real"], batch["fft"])
        loss, parts = total_loss(out, batch["targets"], step, beta, warmup_mse, aux_weight)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        with torch.no_grad():
            d = min(ema_decay, (1 + step) / (10 + step))
            for pe, p in zip(ema.parameters(), model.parameters()):
                pe.lerp_(p, 1 - d)
        seen += batch_size

        if (step + 1) % log_every == 0:
            rate = seen / (time.time() - clock)
            log(f"step {step + 1:7d}  loss {loss.item():9.4f}  lr {scheduler.get_last_lr()[0]:.2e}  {rate:7.0f} img/s")
            seen, clock = 0, time.time()

        last = step + 1 == steps
        out_of_time = time_limit is not None and time.time() - t0 > 60 * time_limit
        if (step + 1) % val_every == 0 or last or out_of_time:
            val_out = predict(ema, generator, val.images, amp_dtype=amp_dtype)
            metrics = validation_metrics(val_out, val.targets, pspace)
            metrics["step"] = step + 1
            if writer is None:
                new = not os.path.exists(metrics_path)
                metrics_file = open(metrics_path, "a", newline="")
                writer = csv.DictWriter(metrics_file, fieldnames=["step"] + [k for k in metrics if k != "step"])
                if new:
                    writer.writeheader()
            writer.writerow(metrics)
            metrics_file.flush()
            log(f"  val step {step + 1}: nll {metrics['val_nll']:.4f}  " +
                "  ".join(f"{k.split('.', 1)[1]} {v:.3f}" for k, v in metrics.items() if k.startswith("deg.")))
            if step + 1 > warmup_mse and metrics["val_nll"] < best:
                best = metrics["val_nll"]
                payload = state_dict(step + 1)
                payload.update(calibration=calibration_factors(val_out, val.targets), val_metrics=metrics)
                for key in ("optimizer", "scheduler", "model"):
                    payload.pop(key)
                save_checkpoint(best_path, payload, config.storage)
        if (step + 1) % ckpt_every == 0 or last or out_of_time:
            save_checkpoint(last_path, state_dict(step + 1), config.storage)
        if out_of_time:
            log(f"time limit reached after {step + 1} steps; resume to continue")
            break
    if metrics_file is not None:
        metrics_file.close()
    if not os.path.exists(best_path):
        payload = state_dict(step + 1)
        val_out = predict(ema, generator, val.images, amp_dtype=amp_dtype)
        payload.update(calibration=calibration_factors(val_out, val.targets),
                       val_metrics=validation_metrics(val_out, val.targets, pspace))
        for key in ("optimizer", "scheduler", "model"):
            payload.pop(key)
        save_checkpoint(best_path, payload, config.storage)
    return out_dir
