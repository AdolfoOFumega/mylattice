"""Worked example of the paper section: ML inference of the exact Figure 1 image.

The 3rd-order density of Figure 1 (Figures_paper/Figure_1/new_calculation/fig1_3rd_ml_grid.npz) is
analysed (i) as is, (ii) with white noise (0.2 of the image std) and (iii) with white noise and the full
STM artifact model of the config. For each: network -> moire-twin screening -> refinement, compared with
the true parameters.

    python examples/ml/fig1_bilayer/fig1_worked_example.py --checkpoint best.pt --image fig1_3rd_ml_grid.npz --out OUT
"""
import argparse
import copy
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))
from mylattice.ml.config import load_config  # noqa: E402
from mylattice.ml.generator import SyntheticGenerator  # noqa: E402
from mylattice.ml.infer import run_inference  # noqa: E402

CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig1_bilayer_paper.yaml")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--noise", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    config = load_config(CONFIG)
    gen = SyntheticGenerator(config, "cpu")
    with np.load(args.image) as f:
        clean, dx = f["data"].astype(np.float64), float(f["dx"])
    clean = (clean - clean.mean()) / clean.std()
    truth = gen.pspace.to_dict(gen.pspace.from_dict(config.reference_fit))
    variants = {"clean": clean}
    g = torch.Generator().manual_seed(args.seed)
    variants["white_noise"] = clean + args.noise * torch.randn(clean.shape, generator=g, dtype=torch.float64).numpy()
    spec = copy.deepcopy(config.artifacts)
    spec["white_noise"] = dict(spec.get("white_noise", {}), std=[args.noise, args.noise])
    spec.pop("drift", None)
    gen.artifacts.spec = spec
    with torch.no_grad():
        noisy, _ = gen.artifacts.apply(torch.tensor(clean[None], dtype=torch.float32), g)
    variants["stm_artifacts"] = noisy[0].double().numpy()
    for name, image in variants.items():
        out = os.path.join(args.out, name)
        os.makedirs(out, exist_ok=True)
        np.savez_compressed(os.path.join(out, "measurement.npz"), data=image.astype(np.float32), dx=dx)
        with open(os.path.join(out, "truth.json"), "w") as f:
            json.dump(truth, f, indent=1)
        ns = argparse.Namespace(config=CONFIG, image=os.path.join(out, "measurement.npz"), checkpoint=[args.checkpoint],
                                init="reference", no_refine=False, no_twins=False, no_prior=False, prior_weight=100.0,
                                iterations=800, out=os.path.join(out, "infer"), device="cpu",
                                truth=os.path.join(out, "truth.json"))
        print(f"===== {name}")
        run_inference(ns, use_network=True, log=lambda m: print(m, flush=True))


if __name__ == "__main__":
    main()
