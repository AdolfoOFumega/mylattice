"""
Figure 4 of the paper: relaxed bilayer SnTe on 2H-NbSe2 with a unidirectional 3x1 CDW of the substrate.

The inference of the paper (network + refinement) used a fifth-order model with SnTe (rectangular), NbSe2 (triangular) and the
3x1 CDW as a stripe whose wavevector is one third of a NbSe2 reciprocal vector (data/snte_nbse2_fit.json; network
estimates in data/snte_nbse2_estimates.json). This script prints the parameters, rebuilds the reconstructions of
Fig. 4(d-g) with and without the CDW on the field of view of the measurement (25 x 25 nm^2), and lists the Fourier
peaks: the stripe-like contrast and most peaks are moire harmonics of SnTe and NbSe2, the weak CDW adds the peaks
at +-q_CDW. Finally it identifies the Fourier peaks of an image: by default the synthetic stand-in of the
measurement (data/measurements/, not a measurement), or the measured image with --image.

Run:      python snte_nbse2.py                                 (a few seconds, no GPU, no PyTorch)
          python snte_nbse2.py --image scan.png --size 250     (with the measured image)
Output:   output/snte/with_cdw.png, without_cdw.png, harmonics.csv, system.yaml, comparison/
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")

from mylattice import Heterostructure, analysis

HERE = os.path.dirname(os.path.abspath(__file__))
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--image", default=os.path.join(HERE, "data", "measurements", "snte_nbse2_synthetic.txt"),
                    help="STM image to analyse (default: the synthetic stand-in of the measurement, see "
                         "data/measurements/README.md)")
parser.add_argument("--no-image", action="store_true", help="only the model, no comparison with an image")
parser.add_argument("--size", type=float, help="width of the measured image in Angstrom")
parser.add_argument("--channel", default=0, help="channel of a raw file")
parser.add_argument("--out", default=os.path.join(HERE, "output", "snte"))
args = parser.parse_args()
os.makedirs(args.out, exist_ok=True)

system = Heterostructure.from_fit(os.path.join(HERE, "data", "snte_nbse2_fit.json"))
system.name = "SnTe on NbSe2 with a 3x1 CDW (paper, Fig. 4)"
estimates = json.load(open(os.path.join(HERE, "data", "snte_nbse2_estimates.json")))
print(system.summary())
print("\nparameters of the paper (68 % intervals, calibrated on synthetic test images):")
for key, e in estimates["estimates"].items():
    interval = "not constrained by the fit" if e["low68"] is None else f"{e['low68']:.4f} - {e['high68']:.4f}"
    print(f"  {key:10s} {e['value']:9.4f}  ({interval})")
nbse2, cdw = system.layer("NbSe2"), system.layer("CDW1Q")
print(f"\nCDW period {cdw.a:.3f} A = {cdw.a / (nbse2.a * 3 ** 0.5 / 2):.3f} NbSe2 row spacings (3x1); "
      f"CDW amplitude {cdw.amplitude / nbse2.amplitude:.0%} of that of NbSe2")

image = estimates["image"]
size, pixels = image["pixels"] * image["pixel_size_A"], image["pixels"]
for label, model in (("with_cdw", system), ("without_cdw", system.copy())):
    if label == "without_cdw":
        model.layer("CDW1Q").amplitude = 0.0
    sim = model.simulate(size=size, pixels=pixels)
    title = "SnTe/NbSe2 with the CDW" if label == "with_cdw" else "SnTe/NbSe2 without the CDW"
    sim.plot(kmax=3.2, min_amplitude=0.02, max_order=3, title=title + " (circles: harmonics up to third order)",
             path=os.path.join(args.out, f"{label}.png"))
table = system.harmonics(min_amplitude=1e-3, max_q=3.2)
table.to_csv(os.path.join(args.out, "harmonics.csv"))
system.save(os.path.join(args.out, "system.yaml"))
print("\nFourier peaks involving the CDW:")
print(table.filter(layers="CDW1Q").to_text(10))

if not args.no_image:
    channel = int(args.channel) if str(args.channel).isdigit() else args.channel
    measured = analysis.load(args.image, size=args.size, channel=channel)
    print(f"\nimage: {args.image}" + ("  (SYNTHETIC stand-in, not a measurement)" if "synthetic" in args.image else ""))
    # the fit includes the registry and scan drift of the paper image (and of its synthetic stand-in); for an image
    # of your own, start from your own system file (tutorial)
    result = analysis.compare(measured, system, out=os.path.join(args.out, "comparison"), kmax=3.2, max_order=3)
    print(analysis.assignments_to_text(result["assignments"], 30))
print(f"\nresults in {args.out}")
