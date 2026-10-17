"""
Compare two inference protocols on synthetic test images of known parameters:

  network     the protocol of the paper: network estimate + refinement (moire twins screened, network prior,
              calibrated intervals) = mylattice.ml.api.infer_network + refine
  peaks       no network: the nominal system (centres of the network priors, i.e. database lattice constants and
              arbitrary angles) -> analysis.start_from_peaks -> ml.api.refine_from_system (the GUI buttons "Set my
              system from these peaks" + "No network: refine my system")

Images: the test split of the network config ("wide": the whole training range) or of its step-2 config ("local":
narrow priors around the parameters inferred for the measurement of the paper), with the STM artifacts of the
training images. Errors in physical units: lattice constants (%), absolute angles (deg), gauge-free amplitude
ratios A_l / A_ref, beta A_ref, gamma (log ratios), z (Angstrom).

    python tools/compare_protocols.py --networks NETS --system nibr2_hopg --images wide --start 0 --count 8 \\
        --out bench/nibr2_hopg_wide_000.json
    python tools/compare_protocols.py --summary bench/*.json          (table of both protocols)

Each image is written as soon as it is done; an image that fails is recorded and the bundle goes on.
"""
import argparse
import glob
import json
import math
import os
import sys
import time
import traceback

import numpy as np


def _wrap(d, period):
    return (d + period / 2) % period - period / 2


def errors(truth, est, reference):
    """Errors of a Heterostructure against the truth (same layer names)."""
    from mylattice.heterostructure import ANGLE_PERIOD
    out = {"a_pct": {}, "angle_deg": {}, "amp_log": {}}
    for lt in truth.layers:
        if lt.tie is not None:
            continue                                   # superstructures follow their parent
        a_t, b_t, g_t = truth.geometry(lt)
        a_e, b_e, g_e = est.geometry(est.layer(lt.name))  # the estimate may tie it (e.g. the nominal system)
        period = ANGLE_PERIOD.get(lt.lattice_type, 360.0)
        da, dg = 100.0 * (a_e / a_t - 1.0), float(_wrap(g_e - g_t, period))
        if lt.lattice_type == "rectangular":
            # the same lattice rotated by 90 deg with a and b exchanged
            da2, dg2 = 100.0 * (b_e / a_t - 1.0), float(_wrap(g_e + 90.0 - g_t, period))
            if abs(da2) + 10 * abs(dg2) < abs(da) + 10 * abs(dg):
                da, dg = da2, dg2
        out["a_pct"][lt.name] = da
        out["angle_deg"][lt.name] = dg
    A_t, A_e = truth.layer(reference).amplitude, est.layer(reference).amplitude
    for lt in truth.layers:
        if lt.name != reference:
            out["amp_log"][lt.name] = float(math.log(max(est.layer(lt.name).amplitude, 1e-12) / A_e)
                                            - math.log(max(lt.amplitude, 1e-12) / A_t))
    out["betaA_log"] = float(math.log(max(est.beta * A_e, 1e-12)) - math.log(max(truth.beta * A_t, 1e-12)))
    out["gamma_log"] = float(math.log(max(est.gamma, 1e-12)) - math.log(max(truth.gamma, 1e-12)))
    out["z"] = float(est.z - truth.z)
    out["geometry_ok"] = bool(max(abs(v) for v in out["a_pct"].values()) < 0.5
                              and max(abs(v) for v in out["angle_deg"].values()) < 0.2)
    return out


def run(args):
    import torch
    from mylattice.analysis import start_from_peaks
    from mylattice.heterostructure import Heterostructure
    from mylattice.io import STMImage
    from mylattice.ml.api import infer_network, load_network, refine, refine_from_system
    from mylattice.ml.config import load_config
    from mylattice.ml.evaluate import SPLIT_SEEDS
    from mylattice.ml.generator import SyntheticGenerator
    from mylattice.ml.networks import nominal_system, scan
    from mylattice.ml.refine_benchmark import recipe_subset

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    info = next(i for i in scan([args.networks]) if i.name == args.system)
    network = load_network(info)
    reference = info.config.system.lattices[info.config.system.reference_index].name
    if args.images == "local":
        path = os.path.join(args.networks, f"{args.system}_step2.yaml")
        src = SyntheticGenerator(load_config(path), "cpu")
    else:
        src = SyntheticGenerator(info.config, "cpu")
    grid = src.grid
    if grid.n != info.pixels or abs(grid.dx - info.pixel_size) > 1e-9:
        raise SystemExit("the test images and the network use different grids")
    recipe = src.make_recipe(args.n_recipe, SPLIT_SEEDS["test"])
    images, truth, _ = recipe_subset(src, recipe, args.start, args.count)
    pspace = src.pspace
    nominal = nominal_system(info)
    rows = []
    if os.path.exists(args.out):                               # resume a bundle
        rows = json.load(open(args.out))["rows"]
    done = {r["index"] for r in rows}

    def save():
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        tmp = args.out + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"system": args.system, "images": args.images, "reference": reference, "rows": rows}, f,
                      indent=1)
        os.replace(tmp, args.out)

    for i in range(images.shape[0]):
        index = args.start + i
        if index in done:
            continue
        row = {"index": index}
        try:
            true_system = Heterostructure.from_fit(pspace.to_dict({k: v.to(torch.float64) for k, v in truth.items()},
                                                                  i))
            image = STMImage(images[i].numpy(), grid.dx, {"path": f"synthetic_{args.system}_{index}"})
            row["truth"] = true_system.to_dict()
            # ---------------------------------------------------------------- network + refinement
            t0 = time.time()
            net = infer_network(image, network)
            t1 = time.time()
            fit = refine(net, iterations=args.iterations)
            t2 = time.time()
            row["network_only"] = errors(true_system, net.system(), reference)
            row["network"] = dict(errors(true_system, fit.system(), reference), seconds=t2 - t0,
                                  seconds_network=t1 - t0, corr=fit.metrics["real_space_corr"],
                                  fftcorr=fit.metrics["log_fft_corr"])
            # ---------------------------------------------------------------- peaks + refinement
            t0 = time.time()
            start, report = start_from_peaks(image, nominal.copy())
            t1 = time.time()
            fit2 = refine_from_system(image, start, iterations=args.iterations)
            t2 = time.time()
            row["peaks_start"] = dict(errors(true_system, start, reference),
                                      methods={r["layer"]: r["method"] for r in report})
            row["peaks"] = dict(errors(true_system, fit2.system(), reference), seconds=t2 - t0,
                                seconds_start=t1 - t0, corr=fit2.metrics["real_space_corr"],
                                fftcorr=fit2.metrics["log_fft_corr"])
            print(f"image {index}: network {'ok' if row['network']['geometry_ok'] else 'WRONG'} "
                  f"({row['network']['seconds']:.0f} s, corr {row['network']['corr']:.3f}); peaks "
                  f"{'ok' if row['peaks']['geometry_ok'] else 'WRONG'} ({row['peaks']['seconds']:.0f} s, corr "
                  f"{row['peaks']['corr']:.3f}; start {row['peaks_start']['methods']})", flush=True)
        except Exception as err:                               # recorded; the bundle goes on
            row["failed"] = f"{type(err).__name__}: {err}"
            print(f"image {index}: FAILED {row['failed']}", flush=True)
            traceback.print_exc()
        rows.append(row)
        save()
    print(f"wrote {args.out} ({len(rows)} images)")


PROTOCOLS = {"network_only": "network estimate only", "network": "network + refinement (paper)",
             "peaks_start": "start from the peaks only", "peaks": "peaks + refinement (no network)"}


def _main_layers(row, reference):
    """Untied layers with at least 10 % of the amplitude of the reference in the truth (the others are faint)."""
    layers = {l["name"]: l for l in row["truth"]["layers"]}
    a_ref = layers[reference].get("amplitude", 1.0)
    return [n for n, l in layers.items() if "tie" not in l and l.get("amplitude", 0.0) >= 0.1 * a_ref]


def _ok(e, names, da=0.5, dg=0.2):
    return all(abs(e["a_pct"][n]) < da and abs(e["angle_deg"][n]) < dg for n in names if n in e["a_pct"])


def summary(paths, markdown=False):
    """Table of the protocols per system and image set: success on the main lattices, errors per lattice."""
    groups = {}
    for path in sorted(paths):
        d = json.load(open(path))
        if os.path.basename(path).startswith("pilot"):
            continue
        g = groups.setdefault((d["system"], d["images"]), {"reference": d["reference"], "rows": []})
        g["rows"] += d["rows"]
    for (system, images), g in sorted(groups.items()):
        rows = [r for r in g["rows"] if "failed" not in r]
        failed = len(g["rows"]) - len(rows)
        print(f"\n### {system}, {images} images ({len(rows)} images" + (f", {failed} failed" if failed else "") + ")")
        if not rows:
            continue
        layers = list(rows[0]["network"]["a_pct"])
        print("| protocol | geometry ok (main lattices) | " + " | ".join(f"{n}: median a err, angle err (ok)"
                                                              for n in layers)
              + " | beta A | gamma | z (A) | corr | time (s) |")
        print("|---" * (len(layers) + 7) + "|")
        for proto, label in PROTOCOLS.items():
            es = [(r, r[proto]) for r in rows if proto in r]
            if not es:
                continue
            ok = sum(_ok(e, _main_layers(r, g["reference"])) for r, e in es)
            cells = [label, f"{ok}/{len(es)}"]
            for n in layers:
                da = np.median([abs(e["a_pct"][n]) for _, e in es])
                dg = np.median([abs(e["angle_deg"][n]) for _, e in es])
                okn = sum(abs(e["a_pct"][n]) < 0.5 and abs(e["angle_deg"][n]) < 0.2 for _, e in es)
                cells.append(f"{da:.2f} %, {dg:.2f}° ({okn}/{len(es)})")
            cells.append(f"{100 * np.median([math.expm1(abs(e['betaA_log'])) for _, e in es]):.0f} %")
            cells.append(f"{100 * np.median([math.expm1(abs(e['gamma_log'])) for _, e in es]):.0f} %")
            cells.append(f"{np.median([abs(e['z']) for _, e in es]):.2f}")
            cells.append(f"{np.median([e['corr'] for _, e in es]):.3f}" if "corr" in es[0][1] else "")
            cells.append(f"{np.median([e['seconds'] for _, e in es]):.0f}" if "seconds" in es[0][1] else "")
            print("| " + " | ".join(cells) + " |")
        starts = [r["peaks_start"].get("methods", {}) for r in rows if "peaks_start" in r]
        if starts:
            print("\nstart from the peaks, per lattice: " + "; ".join(
                f"{n}: " + ", ".join(f"{m} {sum(1 for s in starts if s.get(n) == m)}" for m in
                                     ("peaks", "moire search", "kept") if any(s.get(n) == m for s in starts))
                for n in starts[0]))
    print("\ngeometry ok: lattice constants within 0.5 % and angles within 0.2 deg of the truth, for every lattice "
          "with at least 10 % of the amplitude of the reference; per lattice: median absolute errors and the number "
          "of images within these limits; beta A (gauge-free), gamma: median relative errors; corr: real-space "
          "correlation of the final reconstruction with the image.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--networks", help="folder with the networks (manifest.json, NAME.yaml, NAME_step2.yaml, runs/)")
    p.add_argument("--system", help="network name (fig1_bilayer, nibr2_hopg, snte_nbse2, tase2_hopg)")
    p.add_argument("--images", choices=["wide", "local"], default="wide")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=8)
    p.add_argument("--n-recipe", type=int, default=8192)
    p.add_argument("--iterations", type=int, default=600)
    p.add_argument("--out")
    p.add_argument("--summary", nargs="+", help="JSON files of bundles: print the comparison table")
    args = p.parse_args(argv)
    if args.summary:
        paths = [q for s in args.summary for q in (glob.glob(s) or [s])]
        summary(paths)
    else:
        if not (args.networks and args.system and args.out):
            p.error("--networks, --system and --out are needed (or --summary)")
        run(args)


if __name__ == "__main__":
    sys.exit(main())
