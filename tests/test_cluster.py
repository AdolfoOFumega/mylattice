"""Training on a cluster (mylattice.ml.cluster), without a cluster: scripts, parsing, profiles, local jobs."""
import io
import os
import subprocess
import sys
import tarfile

import pytest

from mylattice.ml.cluster import jobs as J
from mylattice.ml.cluster.profiles import DEFAULT_PROFILES, Profile, load_profiles, save_profiles


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    """User configuration and data folders in tmp_path (on every operating system)."""
    import platformdirs
    monkeypatch.setattr(platformdirs, "user_config_dir", lambda *a, **k: str(tmp_path / "config"))
    monkeypatch.setattr(platformdirs, "user_data_dir", lambda *a, **k: str(tmp_path / "data"))
    return tmp_path


def test_minutes():
    assert J._minutes("12:00:00") == 720
    assert J._minutes("1-00:30:00") == 1470
    assert J._minutes("30:00") == 30
    assert J._minutes("45") == 45


def test_scripts_respect_the_cluster_policy():
    p = Profile("triton", DEFAULT_PROFILES["triton"])
    train = J.train_script("net", p, "/w/net", "/w/code/x.tar.gz")
    assert "#SBATCH --gpus=1" in train and "--time=12:00:00" in train
    assert "--time-limit 700" in train                                    # stops 20 min before the Slurm limit
    assert "tar xzf /w/code/x.tar.gz -C $CODE" in train and "export PYTHONPATH=$CODE/src" in train
    assert "source activate $WRKDIR/mylattice-env" in train
    assert "test -s runs/net/best.pt" in train
    bench = J.bench_script("net", p, "/w/net", "/w/code/x.tar.gz", bundles=8, count=32)
    assert "#SBATCH --array=0-7%8" in bench and "--count 32" in bench
    assert "calibrate-refine bench/bench_*.npz --out runs/net/refine_calibration.json" in bench
    assert "mkdir bench/.finalize" in bench                               # only one bundle calibrates
    setup = J.setup_script(p, "/w/setup")
    assert "#SBATCH --time=01:00:00" in setup and "mamba create" in setup     # environments are built by Slurm


def test_sacct_parsing_and_summary():
    text = "123|COMPLETED\n123.batch|COMPLETED\n124_0|RUNNING\n124_1|PENDING\n125|FAILED\n"
    states = J._parse_sacct(text)
    assert J._summary(states["123"]) == "completed"
    assert J._summary(states["124"]) == "running"
    assert J._summary(states["125"]) == "failed"
    assert J._summary([]) == "unknown"
    assert J._summary(["CANCELLED by 1"]) in ("failed", "unknown")


def test_profiles_round_trip(isolated):
    profiles = load_profiles()
    assert {"triton", "generic-slurm"} <= set(profiles)
    mine = dict(DEFAULT_PROFILES["triton"], remote_root="/scratch/me/runs")
    path = save_profiles({"mine": mine})
    assert path.startswith(str(isolated))
    again = load_profiles()
    assert again["mine"]["remote_root"] == "/scratch/me/runs" and again["mine"].target == "triton.aalto.fi"
    with pytest.raises(ValueError, match="unknown key"):
        Profile("bad", {"host": "x", "partitions": "gpu"})


def test_code_archive_contains_the_package():
    data = J.code_archive()
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        names = tar.getnames()
    assert "src/mylattice/__init__.py" in names and "src/mylattice/ml/cluster/jobs.py" in names
    assert not any("__pycache__" in n for n in names)


def test_jobs_are_recorded(isolated):
    job = J.Job(id="net-1", name="net", where="cluster", profile="triton", remote_dir="/w/net",
                slurm={"train": "1", "bench": "2"}, state="submitted", steps=100, submitted="2026-01-01 10:00:00")
    job.note("submitted")
    job.save()
    jobs = J.list_jobs()
    assert [j.id for j in jobs] == ["net-1"] and jobs[0].slurm["bench"] == "2"


def test_cluster_cli_without_torch(isolated):
    code = ("import sys; sys.modules['torch'] = None\n"
            "from mylattice.ml.cli import main\n"
            "main(['cluster', 'profiles'])\n")
    env = dict(os.environ, PYTHONPATH=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert "triton" in out.stdout, out.stderr
