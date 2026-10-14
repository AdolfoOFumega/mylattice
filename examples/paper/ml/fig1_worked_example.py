"""
Worked example of the ML section (Fig. 2) that runs on a laptop: a synthetic STM measurement of the Fig. 1
system with realistic artifacts, analysed without a GPU.

  1. `mylattice-ml synth`: the third-order image of Fig. 1 (true parameters in ../data/fig1_truth.json) with the STM
     artifacts of the training images and white noise of 0.2 times the image standard deviation.
  2. A rough starting model, as an experimentalist would read it off the FFT (lattice constants off by 2 %,
     angles by 1 deg, amplitudes and beta off by 50 %), written as a system file.
  3. `mylattice compare`: which measured peaks the starting model explains.
  4. `mylattice fit`: gradient refinement on the CPU (about a minute) of all parameters.
  5. The recovered parameters against the true ones.
  6. If the trained networks of the paper are installed (docs/ml_inference.md), the protocol of the paper on the
     same image: network estimate + refinement (mylattice-ml infer), on the CPU and without a starting model, with
     calibrated 68 % intervals.

Steps 2-4 show the refinement from a rough starting model; the paper starts it from the estimate of the trained
network instead (step 6), so that no starting model is needed.

Requires: PyTorch (pip install "mylattice[ml]").
Run:      python fig1_worked_example.py
Output:   output/fig1_worked_example/ (measurement, start_system.yaml, comparison_start/, fit/)
"""
import json
import os

import matplotlib
matplotlib.use("Agg")

from mylattice import Heterostructure, Layer, analysis
from mylattice.fitting import fit_image
from mylattice.ml.cli import main as ml

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "output", "fig1_worked_example")
os.makedirs(OUT, exist_ok=True)
truth_file = os.path.join(HERE, "..", "data", "fig1_truth.json")

# 1. synthetic measurement (equivalent command: mylattice-ml synth fig1_bilayer.yaml --truth ../data/fig1_truth.json
#    --noise 0.2 --seed 3 --out <folder>)
ml(["synth", os.path.join(HERE, "fig1_bilayer.yaml"), "--truth", truth_file, "--noise", "0.2", "--seed", "3",
    "--out", OUT])
measurement = os.path.join(OUT, "measurement.npz")

# 2. rough starting model
start = Heterostructure([Layer("I", "triangular", a=6.0 * 1.02, angle=1.0, amplitude=1.0),
                         Layer("II", "triangular", a=5.0 * 0.98, angle=15.0 + 1.0, amplitude=0.62 * 1.5)],
                        order=3, beta=0.32 * 1.5, gamma=1.0, z=1.0, name="Fig. 1 system, rough start")
start.save(os.path.join(OUT, "start_system.yaml"))

# 3. how much of the measurement does the starting model explain?
image = analysis.load(measurement)
first = analysis.compare(image, start, out=os.path.join(OUT, "comparison_start"))
n_ok = sum(a["label"] != "unassigned" for a in first["assignments"])
print(f"starting model: {n_ok} of {len(first['assignments'])} measured peaks explained")

# 4. refinement on the CPU (equivalent command: mylattice fit start_system.yaml measurement.npz --out fit)
fitted = fit_image(start, measurement, out=os.path.join(OUT, "fit"), a_range=0.05, angle_range=3.0)

# 5. recovered against true parameters
truth = Heterostructure.from_fit(json.load(open(truth_file)))
print("\n            true      start     fitted")
for lt, ls, lf in zip(truth.layers, start.layers, fitted.layers):
    print(f"a_{lt.name:3s}    {lt.a:8.4f}  {ls.a:8.4f}  {lf.a:8.4f}   A")
    wrap = lambda angle: (angle + 30) % 60 - 30  # noqa: E731  (triangular lattices: angles modulo 60 deg)
    print(f"angle_{lt.name:3s}{wrap(lt.angle):8.3f}  {wrap(ls.angle):8.3f}  {wrap(lf.angle):8.3f}   deg")
# amplitudes and beta are defined up to (A, beta) -> (lambda A, beta / lambda): compare A_II / A_I and beta * A_I
ratio = lambda s: s.layers[1].amplitude / s.layers[0].amplitude  # noqa: E731
print(f"A_II/A_I   {ratio(truth):8.4f}  {ratio(start):8.4f}  {ratio(fitted):8.4f}")
print(f"beta*A_I   {truth.beta * truth.layers[0].amplitude:8.4f}  {start.beta:8.4f}  "
      f"{fitted.beta * fitted.layers[0].amplitude:8.4f}")
print(f"gamma      {truth.gamma:8.4f}  {start.gamma:8.4f}  {fitted.gamma:8.4f}")

# 6. the protocol of the paper with its trained network (if installed in ml/runs/, see docs/ml_inference.md):
#    network estimate + refinement on the CPU, without any starting model (about a minute)
network = os.path.join(HERE, "runs", "fig1_bilayer", "best.pt")
if os.path.exists(network):
    ml(["infer", os.path.join(HERE, "fig1_bilayer.yaml"), "--image", measurement, "--truth",
        os.path.join(OUT, "truth.json"), "--out", os.path.join(OUT, "network_refined")])
else:
    print("\n(the trained network of the paper is not installed: skipping the network estimate)")
print(f"\nresults in {OUT}")
