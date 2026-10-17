"""Default STM artifact model and training settings of the ML configs (no torch needed)."""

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
