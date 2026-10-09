"""Generate the regression fixtures from the paper-baseline version of mylattice.

Run once, on the `paper-baseline` commit, with the system python3:

    python3 -B tests/generate_baseline.py tests/data/baseline_v0.npz

get_density is called with numpy.savetxt and plt.show patched, so the arrays are
captured at full precision and nothing is written to the working directory. The
STM_density.txt of one tiny case is also stored verbatim to pin the text format.
"""
import json
import os
import subprocess
import sys
import tempfile
from unittest import mock

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(TESTS_DIR), "src"))
sys.path.insert(0, TESTS_DIR)

import cases  # noqa: E402


def main(path):
    if os.path.exists(path):
        raise SystemExit(f"{path} exists; refusing to overwrite the regression fixtures")

    arrays = {}
    for name in cases.CASES:
        out = cases.run_captured(name)
        for key, value in out.items():
            arrays[f"{name}__{key}"] = value
        print(f"{name}: {', '.join(out)}")

    # Verbatim STM_density.txt of a tiny case
    name = cases.TEXT_CASE[0]
    ml, kwargs = cases.build(name)
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            with mock.patch("matplotlib.pyplot.show"):
                ml.get_density(**kwargs)
            plt.close("all")
            with open("STM_density.txt") as f:
                arrays[f"{name}__text"] = np.array(f.read())
        finally:
            os.chdir(cwd)

    sha = subprocess.run(["git", "-C", TESTS_DIR, "rev-parse", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    meta = {"git": sha, "numpy": np.__version__, "scipy": scipy.__version__,
            "python": sys.version.split()[0]}
    arrays["meta"] = np.array(json.dumps(meta))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, **arrays)
    print(f"wrote {path}: {len(arrays)} arrays, meta={meta}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(TESTS_DIR, "data", "baseline_v0.npz"))
