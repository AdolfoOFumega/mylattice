"""
Training jobs on a cluster: one GPU job (training + evaluation), then a CPU array job (benchmark of the refinement on
synthetic test images, in bundles of tens of minutes) whose last bundle calibrates the uncertainties. Jobs are
recorded in the user data folder, so that the GUI follows them across restarts.

Remote layout (remote_root/name/): config.yaml, train.sh, bench.sh, logs/, runs/name/ (best.pt, metrics.csv,
refine_calibration.json), data/ (recipes of the validation and test images), bench/ (bundles).
"""
import io
import json
import os
import shlex
import tarfile
import time

import yaml

from .profiles import Profile
from .transport import SSH, TransportError

PILOT_BENCH = {"bundles": 2, "bundle_images": 6, "iterations": 150}


def _data_dir():
    try:
        from platformdirs import user_data_dir
        return user_data_dir("mylattice", appauthor=False)
    except ImportError:                                       # pragma: no cover
        return os.path.join(os.path.expanduser("~"), ".mylattice")


def jobs_dir():
    return os.path.join(_data_dir(), "jobs")


def networks_dir():
    from ..networks import user_networks_folder
    return user_networks_folder()


def _minutes(time_text):
    """Slurm time 'D-HH:MM:SS', 'HH:MM:SS', 'MM:SS' or 'MM' -> minutes."""
    text = str(time_text).strip()
    days = 0
    if "-" in text:
        d, text = text.split("-", 1)
        days = int(d)
    parts = [int(p) for p in text.split(":")]
    if len(parts) == 1:
        h, m, s = 0, parts[0], 0
    elif len(parts) == 2:
        h, m, s = 0, parts[0], parts[1]
    else:
        h, m, s = parts[-3:]
    return days * 1440 + h * 60 + m + s / 60.0


class Job:
    """A training (record in jobs_dir()/<id>.json)."""

    FIELDS = ("id", "name", "where", "profile", "remote_dir", "slurm", "state", "steps", "submitted", "messages",
              "calibrate", "local", "fetched", "bench")

    def __init__(self, **kw):
        for k in self.FIELDS:
            setattr(self, k, kw.get(k))
        self.slurm = self.slurm or {}
        self.messages = self.messages or []
        self.progress = kw.get("progress")

    @property
    def path(self):
        return os.path.join(jobs_dir(), f"{self.id}.json")

    def save(self):
        os.makedirs(jobs_dir(), exist_ok=True)
        with open(self.path, "w") as f:
            json.dump({k: getattr(self, k) for k in self.FIELDS} | {"progress": self.progress}, f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(**json.load(f))

    def note(self, text):
        self.messages = (self.messages + [f"{time.strftime('%Y-%m-%d %H:%M')} {text}"])[-30:]

    def __repr__(self):
        return f"Job({self.name!r}, {self.where}, {self.state})"


def list_jobs():
    folder = jobs_dir()
    if not os.path.isdir(folder):
        return []
    jobs = []
    for name in sorted(os.listdir(folder)):
        if name.endswith(".json"):
            try:
                jobs.append(Job.load(os.path.join(folder, name)))
            except (OSError, ValueError, TypeError):
                continue
    return sorted(jobs, key=lambda j: j.submitted or "", reverse=True)


# ------------------------------------------------------------------------------------------------- scripts

def _header(name, part, profile, job_dir, kind, extra=()):
    p = profile[part]
    lines = ["#!/bin/bash", f"#SBATCH --job-name=mlat-{name}-{kind}", f"#SBATCH --partition={p['partition']}",
             f"#SBATCH --cpus-per-task={p['cpus']}", f"#SBATCH --mem={p['mem']}", f"#SBATCH --time={p['time']}"]
    if part == "gpu":
        lines.append(f"#SBATCH --gpus={p.get('gpus', 1)}")
    lines += list(extra)
    out = f"{job_dir}/logs/{kind}-%A_%a.out" if kind == "bench" else f"{job_dir}/logs/{kind}-%j.out"
    lines.append(f"#SBATCH --output={out}")
    return lines


def _environment(profile, code_archive, cpus):
    lines = list(profile.get("setup") or [])
    if profile.get("upload_code", True) and code_archive:
        # the code of this version, unpacked on the node (one archive per version in remote_root/code)
        lines += ["CODE=${TMPDIR:-/tmp}/mylattice-code-${SLURM_JOB_ID:-$$}",
                  f"mkdir -p $CODE && tar xzf {shlex.quote(code_archive)} -C $CODE",
                  "export PYTHONPATH=$CODE/src:${PYTHONPATH:-}"]
    lines += ["export MPLBACKEND=Agg", f"export OMP_NUM_THREADS={cpus}"]
    return lines


def train_script(name, profile, job_dir, code_dir, eval_n=8192):
    py = profile.get("python", "python")
    limit = max(5, int(_minutes(profile["gpu"]["time"]) - 20))
    return "\n".join(_header(name, "gpu", profile, job_dir, "train") + _environment(profile, code_dir,
                                                                                  profile["gpu"]["cpus"]) + [
        f"cd {shlex.quote(job_dir)}",
        "echo \"start $(date) on $(hostname)\"",
        f"{py} -m mylattice.ml train config.yaml --time-limit {limit}",
        f"test -s runs/{name}/best.pt || {{ echo 'TRAIN_FAILED: no best.pt'; exit 1; }}",
        f"{py} -m mylattice.ml evaluate config.yaml --split test --n {eval_n} --out runs/{name}",
        "echo TRAIN_DONE", ""])


def bench_script(name, profile, job_dir, code_dir, bundles, count, iterations=600):
    py = profile.get("python", "python")
    parallel = int(profile.get("max_parallel_bundles", bundles))
    return "\n".join(_header(name, "cpu", profile, job_dir, "bench", [f"#SBATCH --array=0-{bundles - 1}%{parallel}"])
                     + _environment(profile, code_dir, profile["cpu"]["cpus"]) + [
        f"cd {shlex.quote(job_dir)}",
        "mkdir -p bench",
        f"START=$((SLURM_ARRAY_TASK_ID * {count}))",
        "OUT=bench/bench_${SLURM_ARRAY_TASK_ID}.npz",
        f"{py} -m mylattice.ml benchmark-refine config.yaml --checkpoint runs/{name}/best.pt --start $START "
        f"--count {count} --iterations {iterations} --out $OUT",
        "status=$?",
        "if [ $status -ne 0 ] || [ ! -s $OUT ]; then echo \"BUNDLE_FAILED (exit $status)\"; exit 1; fi",
        "echo BUNDLE_DONE",
        f"if [ \"$(ls bench/bench_*.npz 2>/dev/null | wc -l)\" -ge {bundles} ] && mkdir bench/.finalize 2>/dev/null; "
        "then",
        f"  {py} -m mylattice.ml calibrate-refine bench/bench_*.npz --out runs/{name}/refine_calibration.json "
        "&& echo CALIBRATED",
        "fi", ""])


def setup_script(profile, job_dir):
    p = profile["cpu"]
    return "\n".join(["#!/bin/bash", "#SBATCH --job-name=mlat-setup", f"#SBATCH --partition={p['partition']}",
                      "#SBATCH --cpus-per-task=2", "#SBATCH --mem=8G", "#SBATCH --time=01:00:00",
                      f"#SBATCH --output={job_dir}/setup-%j.out", "set -e"] + list(profile.get("create_env") or [])
                     + ["python -c 'import torch, numpy, scipy, yaml; print(\"SETUP_DONE torch\", torch.__version__)'",
                        ""])


# ------------------------------------------------------------------------------------------------- code upload

def _source_tree():
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.dirname(os.path.dirname(here))               # .../src/mylattice


def code_archive():
    """The local mylattice package as a .tar.gz (so that the cluster runs exactly this version)."""
    pkg = _source_tree()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        def skip(info):
            if "__pycache__" in info.name or info.name.endswith(".pyc"):
                return None
            return info
        tar.add(pkg, arcname="src/mylattice", filter=skip)
    return buf.getvalue()


def _version():
    from ... import __version__
    return __version__


def upload_code(ssh, remote_root):
    """Copy the local mylattice to remote_root/code/<version>-<hash>.tar.gz (once per version; one file, unpacked
    by every job on its node); returns its path."""
    import hashlib
    data = code_archive()
    tag = f"{_version()}-{hashlib.sha256(data).hexdigest()[:10]}"
    path = f"{remote_root}/code/mylattice-{tag}.tar.gz"
    if not ssh.exists(path):
        ssh.put_bytes(path, data)
    return path


# ------------------------------------------------------------------------------------------------- actions

def _ssh(profile):
    return SSH.from_profile(profile)


def _check_budget(ssh, remote_root, profile):
    code, out, _ = ssh.run(f"mkdir -p {shlex.quote(remote_root)} && du -sb {shlex.quote(remote_root)} | cut -f1; "
                           f"find {shlex.quote(remote_root)} -type f | wc -l", check=False)
    try:
        size, count = (int(v) for v in out.split()[:2])
    except ValueError:
        return
    if size > float(profile.get("max_gb", 20)) * 1e9 or count > int(profile.get("max_files", 2000)):
        raise TransportError(f"{remote_root} already holds {size / 1e9:.1f} GB in {count} files (limits "
                             f"{profile.get('max_gb')} GB, {profile.get('max_files')} files): remove old trainings "
                             f"there first")


def setup_environment(profile, log=print):
    """Submit the one-time job that creates the Python environment on the cluster (profile 'create_env')."""
    ssh = _ssh(profile)
    root = ssh.expand(profile["remote_root"])
    job_dir = f"{root}/setup"
    ssh.put_bytes(f"{job_dir}/setup.sh", setup_script(profile, job_dir).encode())
    _, out, _ = ssh.run(f"cd {shlex.quote(job_dir)} && sbatch --parsable setup.sh")
    job_id = out.strip().split(";")[0]
    log(f"environment setup submitted as job {job_id} (log: {job_dir}/setup-{job_id}.out)")
    return job_id


def submit(raw_config, profile, calibrate=True, bench=None, eval_n=8192, log=print):
    """
    Upload a network config (dict, see mylattice.ml.builder) and the code, and submit the training (and, with
    calibrate, the benchmark bundles that calibrate the uncertainties). Returns the Job.
    """
    if not isinstance(profile, Profile):
        profile = Profile(getattr(profile, "name", "cluster"), dict(profile))
    name = raw_config["name"]
    ssh = _ssh(profile)
    root = ssh.expand(profile["remote_root"])
    _check_budget(ssh, root, profile)
    job_dir = f"{root}/{name}"
    if ssh.exists(f"{job_dir}/config.yaml"):
        raise TransportError(f"{job_dir} already exists on the cluster: choose another name for the network")
    raw = dict(raw_config)
    raw["storage"] = {"root": job_dir, "max_gb": float(profile.get("max_gb", 20)),
                      "max_files": int(profile.get("max_files", 2000))}
    raw["output"] = f"runs/{name}"
    raw["device"] = "auto"
    code_dir = upload_code(ssh, root) if profile.get("upload_code", True) else ""
    bench = dict(bench or {})
    bundles = int(bench.get("bundles", profile.get("bundles", 8)))
    count = int(bench.get("bundle_images", profile.get("bundle_images", 32)))
    iterations = int(bench.get("iterations", 600))
    ssh.put_bytes(f"{job_dir}/config.yaml", ("# written by mylattice (GUI / cluster.submit)\n"
                                             + yaml.safe_dump(raw, sort_keys=False)).encode())
    ssh.put_bytes(f"{job_dir}/train.sh", train_script(name, profile, job_dir, code_dir, eval_n).encode())
    ssh.run(f"mkdir -p {shlex.quote(job_dir)}/logs")
    _, out, _ = ssh.run(f"cd {shlex.quote(job_dir)} && sbatch --parsable train.sh")
    slurm = {"train": out.strip().split(";")[0]}
    if calibrate:
        ssh.put_bytes(f"{job_dir}/bench.sh", bench_script(name, profile, job_dir, code_dir, bundles, count,
                                                          iterations).encode())
        _, out, _ = ssh.run(f"cd {shlex.quote(job_dir)} && sbatch --parsable --dependency=afterok:{slurm['train']} "
                            f"--kill-on-invalid-dep=yes bench.sh")
        slurm["bench"] = out.strip().split(";")[0]
    job = Job(id=f"{name}-{int(time.time())}", name=name, where="cluster", profile=profile.name, remote_dir=job_dir,
              slurm=slurm, state="submitted", steps=int(raw["train"]["steps"]),
              submitted=time.strftime("%Y-%m-%d %H:%M:%S"), calibrate=bool(calibrate),
              bench={"bundles": bundles, "bundle_images": count, "iterations": iterations})
    job.note(f"submitted to {profile.name}: training job {slurm['train']}"
             + (f", calibration array {slurm['bench']}" if calibrate else ""))
    job.save()
    log(job.messages[-1])
    return job


def _parse_sacct(text):
    states = {}
    for line in text.strip().splitlines():
        parts = line.split("|")
        if len(parts) >= 2:
            job = parts[0].split("_")[0].split(".")[0]
            states.setdefault(job, []).append(parts[1].split()[0] if parts[1] else "")
    return states


def _summary(states):
    """Overall state of the jobs of a Slurm id: running, pending, completed, failed or unknown."""
    if not states:
        return "unknown"
    if any(s in ("RUNNING", "COMPLETING") for s in states):
        return "running"
    if any(s in ("PENDING", "CONFIGURING", "REQUEUED") for s in states):
        return "pending"
    if all(s == "COMPLETED" for s in states):
        return "completed"
    if any(s in ("FAILED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "CANCELLED", "DEADLINE") for s in states):
        return "failed"
    return "unknown"


def refresh(job, profiles=None, log=None):
    """Update the state and the progress of a job (one SSH call); saves the record."""
    if job.where == "local":
        from .local import refresh_local
        return refresh_local(job)
    from .profiles import load_profiles
    profiles = profiles or load_profiles()
    profile = profiles[job.profile]
    ssh = _ssh(profile)
    ids = ",".join(v for v in job.slurm.values() if v)
    run = f"{job.remote_dir}/runs/{job.name}"
    cmd = (f"sacct -n -P -j {ids} --format=JobID,State 2>/dev/null; echo '@@'; "
           f"tail -n 1 {shlex.quote(run)}/metrics.csv 2>/dev/null; echo '@@'; "
           f"ls {shlex.quote(job.remote_dir)}/bench/ 2>/dev/null | grep -c npz; echo '@@'; "
           f"test -s {shlex.quote(run)}/best.pt && echo BEST; test -s {shlex.quote(run)}/refine_calibration.json "
           f"&& echo CAL; echo '@@'; tail -n 3 $(ls -t {shlex.quote(job.remote_dir)}/logs/*.out 2>/dev/null | head -1) "
           f"2>/dev/null")
    _, out, _ = ssh.run(cmd, check=False)
    parts = out.split("@@")
    sacct = _parse_sacct(parts[0]) if parts else {}
    train_state = _summary(sacct.get(job.slurm.get("train"), []))
    bench_state = _summary(sacct.get(job.slurm.get("bench"), [])) if job.slurm.get("bench") else None
    step = None
    if len(parts) > 1 and parts[1].strip():
        try:
            step = int(float(parts[1].strip().split(",")[0]))
        except ValueError:
            step = None
    bundles_done = int(parts[2].strip() or 0) if len(parts) > 2 and parts[2].strip().isdigit() else 0
    flags = parts[3] if len(parts) > 3 else ""
    has_best, has_cal = "BEST" in flags, "CAL" in flags
    tail = parts[4].strip()[-400:] if len(parts) > 4 else ""
    if train_state in ("pending", "running"):
        state = f"training {train_state}"
    elif train_state == "failed":
        state = "training failed"
    elif bench_state in ("pending", "running"):
        state = f"calibration {bench_state}"
    elif bench_state == "failed" and not has_cal:
        state = "calibration failed (network usable)" if has_best else "failed"
    elif has_best and (has_cal or not job.calibrate):
        state = "done" if not job.fetched else "done (downloaded)"
    elif has_best:
        state = "trained"
    else:
        state = job.state or "unknown"
    job.state = state
    job.progress = {"step": step, "steps": job.steps, "bundles_done": bundles_done,
                    "bundles": (job.bench or {}).get("bundles"), "log": tail, "calibrated": has_cal,
                    "trained": has_best}
    job.save()
    return job


def fetch(job, profiles=None, folder=None, log=print):
    """Download the trained network (and its calibration) into the networks folder; returns the local folder."""
    if job.where == "local":
        from .local import fetch_local
        return fetch_local(job, folder)
    from .profiles import load_profiles
    profiles = profiles or load_profiles()
    profile = profiles[job.profile]
    ssh = _ssh(profile)
    run = f"{job.remote_dir}/runs/{job.name}"
    dest = os.path.join(folder or networks_dir(), job.name)
    os.makedirs(dest, exist_ok=True)
    sha = ssh.get_file(f"{run}/best.pt", os.path.join(dest, "best.pt"))
    ssh.get_file(f"{job.remote_dir}/config.yaml", os.path.join(dest, "config.yaml"))
    for optional in ("metrics.csv", "refine_calibration.json", "metrics_test.json"):
        if ssh.exists(f"{run}/{optional}"):
            ssh.get_file(f"{run}/{optional}", os.path.join(dest, optional))
    with open(os.path.join(dest, "network.json"), "w") as f:
        json.dump({"name": job.name, "source": f"trained on {job.profile} ({job.remote_dir})", "sha256": sha,
                   "steps": job.steps, "downloaded": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=1)
    job.fetched = dest
    job.note(f"downloaded to {dest}")
    job.save()
    log(job.messages[-1])
    return dest


def cancel(job, profiles=None):
    if job.where == "local":
        from .local import cancel_local
        return cancel_local(job)
    from .profiles import load_profiles
    profiles = profiles or load_profiles()
    ssh = _ssh(profiles[job.profile])
    ids = " ".join(v for v in job.slurm.values() if v)
    ssh.run(f"scancel {ids}", check=False)
    job.state = "cancelled"
    job.note("cancelled")
    job.save()
    return job
