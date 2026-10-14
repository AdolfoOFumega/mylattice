"""
Figure 3 of the paper: multiferroic NiBr2 on HOPG.

The machine-learning inference of the paper (network + refinement) (third order; HOPG, NiBr2 and the stripe of the multiferroic
order as primary lattices) gave the parameters stored in data/nibr2_hopg_fit.json (with their 68 % intervals in
data/nibr2_hopg_estimates.json). This script
  1. prints the parameters, the twist angle, the moire period and the stripe period,
  2. rebuilds the reconstruction of Fig. 3(d,e) on the field of view of the measurement (256 px, 127.5 A),
     including the registry and the scan drift of the fit,
  3. lists every Fourier peak with its order and origin (output/nibr2/harmonics.csv),
  4. compares the model with an image and identifies its Fourier peaks: by default the synthetic stand-in of the
     measurement (data/measurements/, not a measurement), or the measured image with --image.

Run:      python nibr2_hopg.py                                 (a few seconds, no GPU, no PyTorch)
          python nibr2_hopg.py --image scan.png --size 127.5   (with the measured image)
Output:   output/nibr2/reconstruction.png, harmonics.csv, system.yaml, comparison/
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")

from mylattice import Heterostructure, analysis

HERE = os.path.dirname(os.path.abspath(__file__))
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--image", default=os.path.join(HERE, "data", "measurements", "nibr2_hopg_synthetic.txt"),
                    help="STM image to analyse (default: the synthetic stand-in of the measurement, see "
                         "data/measurements/README.md)")
parser.add_argument("--no-image", action="store_true", help="only the model, no comparison with an image")
parser.add_argument("--size", type=float, help="width of the measured image in Angstrom")
parser.add_argument("--channel", default=0, help="channel of a raw file")
parser.add_argument("--out", default=os.path.join(HERE, "output", "nibr2"))
args = parser.parse_args()
os.makedirs(args.out, exist_ok=True)

system = Heterostructure.from_fit(os.path.join(HERE, "data", "nibr2_hopg_fit.json"))
system.name = "NiBr2 on HOPG (paper, Fig. 3)"
estimates = json.load(open(os.path.join(HERE, "data", "nibr2_hopg_estimates.json")))
print(system.summary())
print("\nparameters of the paper (68 % intervals, calibrated on synthetic test images):")
for key, e in estimates["estimates"].items():
    interval = "not constrained by the fit" if e["low68"] is None else f"{e['low68']:.4f} - {e['high68']:.4f}"
    print(f"  {key:10s} {e['value']:9.4f}  ({interval})")
stripe = system.layer("stripe")
print(f"\nstripe period {stripe.a:.1f} A; reconstruction vs measurement: real-space correlation "
      f"{estimates['metrics']['real_space_corr']:.2f}, log-FFT correlation {estimates['metrics']['log_fft_corr']:.2f}")

# reconstruction on the field of view of the measurement
image = estimates["image"]
sim = system.simulate(size=image["pixels"] * image["pixel_size_A"], pixels=image["pixels"])
sim.plot(kmax=3.3, min_amplitude=0.01, path=os.path.join(args.out, "reconstruction.png"))
table = sim.harmonics(min_amplitude=1e-3)
table.to_csv(os.path.join(args.out, "harmonics.csv"))
system.save(os.path.join(args.out, "system.yaml"))
print("\nstrongest Fourier peaks:")
print(table.to_text(12))

if not args.no_image:
    channel = int(args.channel) if str(args.channel).isdigit() else args.channel
    measured = analysis.load(args.image, size=args.size, channel=channel)
    print(f"\nimage: {args.image}" + ("  (SYNTHETIC stand-in, not a measurement)" if "synthetic" in args.image else ""))
    # the fit includes the registry and scan drift of the paper image (and of its synthetic stand-in); for an image
    # of your own, start from your own system file (tutorial)
    result = analysis.compare(measured, system, out=os.path.join(args.out, "comparison"), kmax=3.3)
    print(analysis.assignments_to_text(result["assignments"], 30))
print(f"\nresults in {args.out}")
