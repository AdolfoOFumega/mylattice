"""
Figure 5 of the paper: 1T-TaSe2 on HOPG, where the substrate induces a sqrt3 x sqrt3 modulation of the
star-of-David charge density wave.

The model has three primary lattices: HOPG, TaSe2 and its sqrt13 x sqrt13 R13.9 CDW. The sqrt3 ring of the measured
FFT (|q_CDW| / sqrt3, rotated by 30 deg) is the third-order harmonic g1(HOPG) - g1(TaSe2) - q_CDW, which lands on
the sqrt3 x sqrt3 R30 position of the CDW lattice for a_HOPG / a_TaSe2 ~ 0.70 and a small twist. The parameters of
the inference of the paper (network + refinement) (fourth order, CDW as amplitude reference, TaSe2 and HOPG tied to the CDW at
their known geometry) are in data/tase2_hopg_fit.json. This script prints them, finds the sqrt3 harmonics in the
table of Fourier peaks, rebuilds the reconstruction of Fig. 5(d,e) on the 10 x 10 nm^2 field of view, and
identifies the Fourier peaks of an image: by default the synthetic stand-in of the measured map
(data/measurements/, not a measurement), or the measured map with --image.

Run:      python tase2_hopg.py                                 (a few seconds, no GPU, no PyTorch)
          python tase2_hopg.py --image map.png --size 104.4    (with the measured map)
Output:   output/tase2/reconstruction.png, harmonics.csv, system.yaml, comparison/
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import numpy as np
from matplotlib.patches import Circle

from mylattice import Heterostructure, analysis

HERE = os.path.dirname(os.path.abspath(__file__))
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--image", default=os.path.join(HERE, "data", "measurements", "tase2_hopg_synthetic.txt"),
                    help="STM image to analyse (default: the synthetic stand-in of the measurement, see "
                         "data/measurements/README.md)")
parser.add_argument("--no-image", action="store_true", help="only the model, no comparison with an image")
parser.add_argument("--size", type=float, help="width of the measured image in Angstrom")
parser.add_argument("--channel", default=0, help="channel of a raw file")
parser.add_argument("--out", default=os.path.join(HERE, "output", "tase2"))
args = parser.parse_args()
os.makedirs(args.out, exist_ok=True)

system = Heterostructure.from_fit(os.path.join(HERE, "data", "tase2_hopg_fit.json"))
system.name = "1T-TaSe2 on HOPG (paper, Fig. 5)"
estimates = json.load(open(os.path.join(HERE, "data", "tase2_hopg_estimates.json")))
print(system.summary())
print("\nparameters of the paper (68 % intervals, calibrated on synthetic test images):")
for key, e in estimates["estimates"].items():
    interval = "not constrained by the fit" if e["low68"] is None else f"{e['low68']:.4f} - {e['high68']:.4f}"
    print(f"  {key:10s} {e['value']:9.4f}  ({interval})")

# the sqrt3 ring: harmonics at |q_CDW| / sqrt3
cdw = system.layer("CDW")
q_cdw = 4 * np.pi / (np.sqrt(3) * cdw.a)
table = system.harmonics(min_amplitude=1e-4, max_q=1.4)
ring = [r for r in table if abs(r["q"] - q_cdw / np.sqrt(3)) < 0.03 * q_cdw]
print(f"\n|q_CDW| = {q_cdw:.4f} 1/A; harmonics on the sqrt3 ring (|q| = {q_cdw / np.sqrt(3):.4f} 1/A):")
for r in ring[:6]:
    print(f"  order {r['order']}, amplitude {r['amplitude']:.4f} of the strongest peak: {r['label']}")

image = estimates["image"]
sim = system.simulate(size=image["pixels"] * image["pixel_size_A"], pixels=image["pixels"])
fig = sim.plot(kmax=1.35, min_amplitude=0.003)
ax = fig.axes[1]                                  # mark the sqrt3 ring in the FFT panel
ax.add_patch(Circle((0, 0), q_cdw / np.sqrt(3), fill=False, ls="--", lw=0.8, color="0.4"))
ax.text(0.0, -q_cdw / np.sqrt(3) - 0.05, "√3 ring", ha="center", va="top", fontsize=8, color="0.3")
fig.savefig(os.path.join(args.out, "reconstruction.png"), dpi=150, bbox_inches="tight")
table.to_csv(os.path.join(args.out, "harmonics.csv"))
system.save(os.path.join(args.out, "system.yaml"))
print("\nNote (paper): the model puts the sqrt3 ring at the measured positions but with a much lower intensity than "
      "measured.")

if not args.no_image:
    channel = int(args.channel) if str(args.channel).isdigit() else args.channel
    measured = analysis.load(args.image, size=args.size, channel=channel)
    print(f"\nimage: {args.image}" + ("  (SYNTHETIC stand-in, not a measurement)" if "synthetic" in args.image else ""))
    # the fit includes the registry and scan drift of the paper image (and of its synthetic stand-in); for an image
    # of your own, start from your own system file (tutorial)
    result = analysis.compare(measured, system, out=os.path.join(args.out, "comparison"), kmax=1.35, min_amplitude=0.003)
    print(analysis.assignments_to_text(result["assignments"], 30))
print(f"\nresults in {args.out}")
