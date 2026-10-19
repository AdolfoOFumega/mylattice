"""
Package trained networks for publication (e.g. a Zenodo record).

    python tools/package_networks.py --out mylattice_paper_networks \
        nibr2_hopg=examples/paper/ml/nibr2_hopg.yaml:/path/to/runs/nibr2_hopg_stripe_o3_hopg6_exp/best.pt \
        nibr2_hopg_step2=/path/to/configs/nibr2_hopg_..._2step.yaml:/path/to/runs/..._2step/best.pt ...

Every entry NAME=CONFIG:CHECKPOINT becomes
    <out>/NAME.yaml            the configuration, with name NAME and output runs/NAME
    <out>/runs/NAME/best.pt    the network (EMA weights, configuration, fingerprint, calibration of the uncertainties)
    <out>/runs/NAME/refine_calibration.json   calibration of the refinement uncertainties, if it is next to the
                               checkpoint (mylattice-ml calibrate-refine)
and <out>/manifest.json lists every network with its SHA-256 checksum, size, training steps, fingerprint and
validation metrics. Unpacking the folder (or the zip archive written next to it) into examples/paper/ml/ makes
`mylattice-ml infer <NAME>.yaml --image ...` use the network directly.
"""
import argparse
import hashlib
import json
import os
import shutil

import torch
import yaml


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("entries", nargs="+", help="NAME=CONFIG:CHECKPOINT")
    parser.add_argument("--out", required=True)
    parser.add_argument("--zip", action="store_true", help="also write <out>.zip")
    parser.add_argument("--readme", help="README file copied into the release")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    manifest = {"description": "Trained networks of the paper 'Machine-learning inference of high-order moire "
                               "modulations in van der Waals heterostructures' (mylattice.ml). Unpack into "
                               "Documents/mylattice/networks (found automatically) or examples/paper/ml/ of the "
                               "mylattice repository; see docs/ml_inference.md.",
                "networks": []}
    for entry in args.entries:
        name, _, rest = entry.partition("=")
        config, _, checkpoint = rest.rpartition(":")
        raw = yaml.safe_load(open(config))
        raw["name"], raw["output"] = name, f"runs/{name}"
        raw.pop("storage", None)
        if raw.get("experiment"):                          # no local paths or crops of a particular image file
            raw["experiment"] = {k: v for k, v in raw["experiment"].items() if k != "crop"}
            raw["experiment"]["path"] = "measured_image.png"
        with open(os.path.join(args.out, f"{name}.yaml"), "w") as f:
            f.write(f"# Configuration of the network {name} (packaged by tools/package_networks.py from "
                    f"{os.path.basename(config)})\n")
            yaml.safe_dump(raw, f, sort_keys=False, default_flow_style=None, width=120)
        dest = os.path.join(args.out, "runs", name, "best.pt")
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copyfile(checkpoint, dest)
        ckpt = torch.load(dest, map_location="cpu", weights_only=False)
        manifest["networks"].append({
            "name": name, "config": f"{name}.yaml", "file": f"runs/{name}/best.pt", "sha256": sha256(dest),
            "bytes": os.path.getsize(dest), "training_steps": int(ckpt.get("step", 0)),
            "fingerprint": ckpt.get("fingerprint"), "source_config": os.path.basename(config),
            "validation": {k: (float(v) if isinstance(v, (int, float)) else v)
                           for k, v in (ckpt.get("val_metrics") or {}).items()
                           if isinstance(v, (int, float, str))}})
        calibration = os.path.join(os.path.dirname(checkpoint), "refine_calibration.json")
        if os.path.exists(calibration):                    # uncertainties of the refinement (calibrate-refine)
            cal = json.load(open(calibration))
            cal.pop("bundles", None)                       # local paths of the benchmark
            with open(os.path.join(os.path.dirname(dest), "refine_calibration.json"), "w") as f:
                json.dump(cal, f, indent=1)
            manifest["networks"][-1]["refine_calibration"] = {"file": f"runs/{name}/refine_calibration.json",
                                                              "n_images": cal.get("n")}
        print(f"{name}: {os.path.getsize(dest) / 1e6:.1f} MB, {ckpt.get('step')} steps")
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    if args.readme:
        shutil.copyfile(args.readme, os.path.join(args.out, "README.md"))
    if args.zip:
        shutil.make_archive(args.out.rstrip("/"), "zip", args.out)
        print(f"wrote {args.out.rstrip('/')}.zip")


if __name__ == "__main__":
    main()
