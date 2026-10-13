"""
Synthetic stand-ins for the measured STM images of the paper (the measured images are not distributed yet).

For every experimental system of the paper, an image is simulated from the parameters inferred from its
measurement (../<system>_fit.json, including the registry and the scan drift of that measurement), on the grid
of the measurement (pixels and pixel size of ../../ml/<system>.yaml), with the STM artifacts of the training
images (noise, scan-line offsets and jitter, adsorbates, 8-bit quantization, ...; one random draw) and white
noise. They are saved as text matrices in the format Gwyddion exports (top row first, '# Width:' header), the
format an experimentalist would export from the measurement software.

THESE ARE NOT MEASUREMENTS. They reproduce the peak positions of the real images and a realistic level of
artifacts, so that every step of the analysis can be run; they will be replaced by the raw data.

Requires PyTorch. Run from this folder:  python make_synthetic_measurements.py
Output: <system>_synthetic.txt and <system>_synthetic_truth.yaml (the parameters used)
"""
import json
import os

import numpy as np

from mylattice import Heterostructure
from mylattice.ml.cli import main as ml

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(os.path.dirname(HERE))
# white-noise level (units of the standard deviation of the clean image), strength of the other artifacts (1 = the
# training ranges) and seed of every system, chosen to look like the measured images
SYSTEMS = {"nibr2_hopg": (0.4, 1.0, 11, "Topography, NiBr2 on HOPG (-1.75 V, 68 pA)"),
           "snte_nbse2": (0.3, 0.6, 12, "Topography, bilayer SnTe on 2H-NbSe2 (20 mV, 200 pA)"),
           "tase2_hopg": (0.3, 0.6, 13, "dI/dV map, 1T-TaSe2 on HOPG (100 mV, 100 pA, Vm 1 mV)")}

for name, (noise, strength, seed, channel) in SYSTEMS.items():
    tmp = os.path.join(HERE, f"_tmp_{name}")
    ml(["synth", os.path.join(PAPER, "ml", f"{name}.yaml"), "--truth", os.path.join(PAPER, "data", f"{name}_fit.json"),
        "--noise", str(noise), "--strength", str(strength), "--seed", str(seed), "--keep-registry", "--out", tmp])
    f = np.load(os.path.join(tmp, "measurement.npz"))
    data, dx = f["data"], float(f["dx"])
    width = data.shape[1] * dx
    with open(os.path.join(HERE, f"{name}_synthetic.txt"), "w") as out:
        out.write(f"# Channel: {channel} -- SYNTHETIC image made by mylattice (see README.md), not a measurement\n")
        out.write(f"# Width: {width / 10:.6g} nm\n# Height: {data.shape[0] * dx / 10:.6g} nm\n# Value units: a.u.\n")
        for row in data[::-1]:                              # top row first, as in an image
            out.write(" ".join(f"{v:.5g}" for v in row) + "\n")
    truth = Heterostructure.from_fit(json.load(open(os.path.join(tmp, "truth.json"))))
    truth.name = f"parameters of {name}_synthetic.txt (synthetic; noise {noise}, artifacts {strength}, seed {seed})"
    truth.save(os.path.join(HERE, f"{name}_synthetic_truth.yaml"))
    for fn in os.listdir(tmp):
        os.remove(os.path.join(tmp, fn))
    os.rmdir(tmp)
    print(f"{name}: {data.shape[1]} px, {width:.1f} A")
