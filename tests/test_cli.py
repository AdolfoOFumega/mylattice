"""The mylattice command line and the example scripts of the paper."""
import os
import subprocess
import sys

import numpy as np
import pytest

from mylattice import Heterostructure
from mylattice.cli import main

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLE = os.path.join(ROOT, "tutorials", "data", "sample_scan.txt")


def test_materials_and_version(capsys):
    main(["materials"])
    out = capsys.readouterr().out
    assert "graphite" in out and "TaSe2-1T" in out
    main(["--version"])
    assert "mylattice" in capsys.readouterr().out


def test_init_simulate_harmonics(in_tmp, capsys):
    main(["init", "my_system.yaml", "--layer", "graphite", "--layer", "TaSe2-1T:sqrt13", "--size", "60"])
    system = Heterostructure.from_file("my_system.yaml")
    assert [l.name for l in system.layers] == ["graphite", "TaSe2-1T", "CDW_TaSe2-1T"]
    with pytest.raises(SystemExit):                      # no overwrite without --force
        main(["init", "my_system.yaml", "--layer", "graphite"])
    main(["simulate", "my_system.yaml", "--pixels", "64", "-n", "5"])
    for name in ("simulation.png", "simulation_harmonics.csv", "simulation_image.txt", "simulation_system.yaml"):
        assert os.path.exists(os.path.join("my_system_simulation", name))
    image = np.loadtxt(os.path.join("my_system_simulation", "simulation_image.txt"))
    assert image.shape == (64, 64)
    main(["harmonics", "my_system.yaml", "--max-order", "2", "-n", "5", "--csv", "h.csv"])
    assert "first order" in capsys.readouterr().out and os.path.exists("h.csv")


def test_peaks_search_compare_on_sample(in_tmp, capsys):
    assert os.path.exists(SAMPLE)
    main(["peaks", SAMPLE, "-n", "10"])
    assert "hexagonal" in capsys.readouterr().out
    with open("s.yaml", "w") as f:
        f.write("layers:\n  - {name: HOPG, material: graphite, angle: 0.0, amplitude: 0.5}\n"
                "  - {name: NiBr2, material: NiBr2, a: 3.36, angle: 6.7}\n"
                "  - {name: stripe, type: stripe, a: 26.1, angle: 66.2, amplitude: 0.1}\n"
                "model: {order: 3, beta: 1.0, gamma: 1.0, z: 2.0}\n")
    main(["search", "s.yaml", SAMPLE, "--layer", "HOPG", "--step", "0.5"])
    out = capsys.readouterr().out
    best = float(out.split("set `angle: ")[1].split("`")[0])
    assert abs((best - 11.2 + 30) % 60 - 30) < 1.5 or abs((best - 40.7 + 30) % 60 - 30) < 1.5   # or its moire twin
    text = open("s.yaml").read().replace("angle: 0.0, amplitude: 0.5", "angle: 12.0, amplitude: 0.5")
    open("s.yaml", "w").write(text)
    main(["compare", "s.yaml", SAMPLE, "--out", "cmp"])
    out = capsys.readouterr().out
    explained, total = (int(v) for v in out.split(" measured peaks explained")[0].split()[-3::2])
    assert explained >= total - 2
    assert os.path.exists(os.path.join("cmp", "comparison.png"))


def test_bad_inputs_exit_cleanly(in_tmp):
    with pytest.raises(SystemExit):
        main(["simulate", "missing.yaml"])
    with open("s.yaml", "w") as f:
        f.write("layers:\n  - {name: A, a: 3.0}\n")
    with pytest.raises(SystemExit):
        main(["compare", "s.yaml", "no_image.npy", "--size", "10"])


@pytest.mark.parametrize("script", ["fig1_two_lattices.py", "nibr2_hopg.py", "snte_nbse2.py", "tase2_hopg.py",
                                    "si_bragg_peaks.py", "si_vacuum_decay.py"])
def test_paper_examples_run(script, tmp_path):
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONPATH=os.path.join(ROOT, "src"))
    run = subprocess.run([sys.executable, os.path.join(ROOT, "examples", "paper", script), "--out", str(tmp_path)],
                         capture_output=True, text=True, env=env, timeout=300)
    assert run.returncode == 0, run.stderr[-2000:]
    assert any(name.endswith(".png") for name in os.listdir(tmp_path))


def test_init_names_layers(in_tmp):
    main(["init", "s.yaml", "--layer", "HOPG=graphite", "--layer", "NiBr2"])
    system = Heterostructure.from_file("s.yaml")
    assert [l.name for l in system.layers] == ["HOPG", "NiBr2"]
    assert system.layer("HOPG").lattice_type == "honeycomb"
    with pytest.raises(SystemExit, match="Unknown material"):
        main(["init", "t.yaml", "--layer", "grafite"])


def test_friendly_errors(in_tmp):
    with open("s.yaml", "w") as f:
        f.write("layers:\n  - {name: A, a: 3.0}\n")
    with pytest.raises(SystemExit, match="not a system file"):
        main(["compare", "scan.png", "s.yaml"])                     # swapped arguments
    np.save("img.npy", np.zeros((16, 16)))
    with pytest.raises(SystemExit, match="--size"):
        main(["peaks", "img.npy"])
    with pytest.raises(SystemExit, match="has no layer"):
        main(["search", "s.yaml", "img.npy", "--size", "30", "--layer", "HOPG"])
