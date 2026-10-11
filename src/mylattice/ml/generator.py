"""Synthetic training data: parameters -> clean image -> artifacts -> network inputs.

Training batches are generated on the fly (on the GPU) and never stored. Fixed sets
(validation, test, benchmarks) are stored as "recipes": the sampled parameters and a
seed, one small file per set. Their images are regenerated deterministically with
seeded CPU generators, chunk by chunk.
"""
import os

import torch

from .artifacts import ArtifactModel
from .params import ParameterSpace
from .preprocess import Preprocessor
from .torch_spectral import Grid, TorchSpectrum

RECIPE_CHUNK = 256


class SyntheticGenerator:
    """Forward model + artifacts + preprocessing of one MLConfig on one device."""

    def __init__(self, config, device="cpu"):
        self.config = config
        self.device = torch.device(device)
        self.grid = Grid(config.image["pixels"], config.image["pixel_size"])
        drift = (config.artifacts.get("drift") or {}).get("max", 0.0)
        self.pspace = ParameterSpace(config.system, drift_max=drift)
        self.structure = config.system.structure()
        types = [lattice.lattice_type for lattice in config.system.lattices]
        self.spectrum = TorchSpectrum(self.structure, types, kappa=config.system.kappa,
                                      cross_weights=config.system.cross_weights).to(self.device)
        band = config.image["bandlimit"]
        self.bandlimit = tuple(band["taper"]) if band.get("enabled") else None
        self.artifacts = ArtifactModel(config.artifacts, self.grid, config.image["fast_axis"])
        self.pre = Preprocessor(config.image, self.grid, device=self.device)

    @property
    def fingerprint(self):
        return self.spectrum.fingerprint

    def _to_device(self, params):
        return {k: v.to(self.device) for k, v in params.items()}

    def render_clean(self, params, out_dtype=torch.float32):
        """Clean standardized images (B, n, n) of physical parameters."""
        fwd = self.pspace.to_forward(self._to_device(params), self.spectrum)
        return self.spectrum(fwd, self.grid, bandlimit=self.bandlimit, normalize="standard", out_dtype=out_dtype)

    def render(self, params, gen, strength=1.0):
        """Noisy images (B, n, n) and artifact levels."""
        clean = self.render_clean(params)
        return self.artifacts.apply(clean, gen, strength)

    def batch(self, n, gen, strength=1.0):
        """A training batch: network inputs, targets and the parameters they came from."""
        params = self._to_device(self.pspace.sample(n, gen))
        noisy, info = self.render(params, gen, strength)
        real, fft = self.pre(noisy)
        return {"real": real, "fft": fft, "targets": self.pspace.encode(params), "params": params, "info": info}

    # --- recipes (fixed sets) ---

    def make_recipe(self, n, seed, strength=1.0, params=None):
        """Sample (or take) n parameter sets; the images follow from the seed."""
        if params is None:
            gen = torch.Generator().manual_seed(int(seed))
            params = self.pspace.sample(n, gen)
        params = {k: v.detach().cpu() for k, v in params.items()}
        return {"params": params, "seed": int(seed), "n": int(params["a"].shape[0]), "strength": float(strength),
                "chunk": RECIPE_CHUNK, "fingerprint": self.fingerprint, "config": self.config.name}

    def recipe_batches(self, recipe):
        """Yield (params, noisy images, artifact info) of a recipe, deterministic on any device."""
        if recipe["fingerprint"] != self.fingerprint:
            raise ValueError("recipe was made for a different harmonic structure")
        params, chunk = recipe["params"], recipe["chunk"]
        for i, start in enumerate(range(0, recipe["n"], chunk)):
            gen = torch.Generator().manual_seed(recipe["seed"] * 1000003 + i + 1)
            sub = {k: v[start:start + chunk] for k, v in params.items()}
            noisy, info = self.render(sub, gen, recipe["strength"])
            yield sub, noisy, info

    def recipe_images(self, recipe, dtype=torch.float16):
        """All noisy images of a recipe (N, n, n), the artifact levels and the parameters."""
        images, infos = [], []
        for _, noisy, info in self.recipe_batches(recipe):
            images.append(noisy.to(dtype))
            infos.append({k: v.cpu() for k, v in info.items()})
        info = {k: torch.cat([d[k] for d in infos]) for k in infos[0]} if infos else {}
        return torch.cat(images), info


def save_recipe(recipe, path, storage=None):
    """Write a recipe (one small file) after checking the storage budget."""
    if storage is not None:
        check_storage(storage, os.path.dirname(os.path.abspath(path)), new_files=1)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(recipe, path)


def load_recipe(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def folder_usage(root):
    """Total size (bytes) and number of files under a folder."""
    size, count = 0, 0
    for directory, _, files in os.walk(root):
        for name in files:
            try:
                size += os.path.getsize(os.path.join(directory, name))
                count += 1
            except OSError:
                pass
    return size, count


def check_storage(storage, target_dir, new_bytes=0, new_files=0):
    """Refuse to write when the project folder would exceed storage.max_gb or storage.max_files."""
    root = os.path.expandvars(str(storage.get("root") or ""))
    if not root or "$" in root or not os.path.isdir(root):
        return
    if not os.path.abspath(target_dir).startswith(os.path.abspath(root)):
        return
    size, count = folder_usage(root)
    max_gb = float(storage.get("max_gb", 20))
    max_files = int(storage.get("max_files", 2000))
    if size + new_bytes > max_gb * 1e9 or count + new_files > max_files:
        raise RuntimeError(f"storage budget exceeded in {root}: {size / 1e9:.2f} GB, {count} files "
                           f"(limits {max_gb} GB, {max_files} files)")
