"""Training on this computer: the same chain as on a cluster (train, evaluate, calibrate) in a background process."""
import json
import os
import subprocess
import sys
import time

import yaml

from .jobs import Job, jobs_dir, networks_dir

CHAIN = r'''
import json, os, subprocess, sys
folder, name, calibrate, bundles, count, iterations = sys.argv[1], sys.argv[2], sys.argv[3] == "1", *map(int, sys.argv[4:7])
def step(label, args):
    with open(os.path.join(folder, "status.json"), "w") as f:
        json.dump({"stage": label}, f)
    code = subprocess.call([sys.executable, "-m", "mylattice.ml"] + args, cwd=folder)
    if code != 0:
        with open(os.path.join(folder, "status.json"), "w") as f:
            json.dump({"stage": label, "failed": True, "code": code}, f)
        sys.exit(code)
step("training", ["train", "config.yaml"])
step("evaluation", ["evaluate", "config.yaml", "--split", "test", "--n", "1024", "--out", f"runs/{name}"])
if calibrate:
    os.makedirs(os.path.join(folder, "bench"), exist_ok=True)
    for b in range(bundles):
        step(f"calibration {b + 1}/{bundles}", ["benchmark-refine", "config.yaml", "--start", str(b * count),
                                                "--count", str(count), "--iterations", str(iterations),
                                                "--out", f"bench/bench_{b}.npz"])
    step("calibration", ["calibrate-refine"] + [f"bench/bench_{b}.npz" for b in range(bundles)]
         + ["--out", f"runs/{name}/refine_calibration.json"])
with open(os.path.join(folder, "status.json"), "w") as f:
    json.dump({"stage": "done"}, f)
'''


def start_local(raw_config, calibrate=False, bench=None, log=print):
    """Start the training of a config (dict) here, in a background process; returns the Job."""
    name = raw_config["name"]
    folder = os.path.join(jobs_dir(), "local", name)
    if os.path.exists(os.path.join(folder, "config.yaml")):
        raise ValueError(f"a local training named {name!r} exists already ({folder}): choose another name")
    os.makedirs(folder, exist_ok=True)
    raw = dict(raw_config)
    raw["storage"] = {"root": folder, "max_gb": 20, "max_files": 2000}
    raw["output"] = f"runs/{name}"
    raw["device"] = "auto"
    with open(os.path.join(folder, "config.yaml"), "w") as f:
        f.write("# written by mylattice (local training)\n" + yaml.safe_dump(raw, sort_keys=False))
    with open(os.path.join(folder, "chain.py"), "w") as f:
        f.write(CHAIN)
    bench = dict(bench or {})
    bundles, count, iterations = (int(bench.get("bundles", 2)), int(bench.get("bundle_images", 16)),
                                  int(bench.get("iterations", 300)))
    src = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    env = dict(os.environ, PYTHONPATH=src + os.pathsep + os.environ.get("PYTHONPATH", ""), MPLBACKEND="Agg")
    logf = open(os.path.join(folder, "training.log"), "w")
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
    proc = subprocess.Popen([sys.executable, "chain.py", folder, name, "1" if calibrate else "0", str(bundles),
                             str(count), str(iterations)], cwd=folder, stdout=logf, stderr=subprocess.STDOUT, env=env,
                            creationflags=flags, start_new_session=sys.platform != "win32")
    job = Job(id=f"{name}-{int(time.time())}", name=name, where="local", profile="this computer", remote_dir=folder,
              state="training running", steps=int(raw["train"]["steps"]), submitted=time.strftime("%Y-%m-%d %H:%M:%S"),
              calibrate=bool(calibrate), local={"pid": proc.pid},
              bench={"bundles": bundles, "bundle_images": count, "iterations": iterations})
    job.note(f"started on this computer (process {proc.pid}; log {folder}/training.log)")
    job.save()
    log(job.messages[-1])
    return job


def _alive(pid):
    try:
        if sys.platform == "win32":
            out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True).stdout
            return str(pid) in out
        os.kill(pid, 0)
        return True
    except (OSError, ProcessLookupError):
        return False


def refresh_local(job):
    folder = job.remote_dir
    status = {}
    try:
        with open(os.path.join(folder, "status.json")) as f:
            status = json.load(f)
    except (OSError, ValueError):
        pass
    step = None
    metrics = os.path.join(folder, "runs", job.name, "metrics.csv")
    if os.path.exists(metrics):
        with open(metrics) as f:
            lines = f.read().strip().splitlines()
        if len(lines) > 1:
            try:
                step = int(float(lines[-1].split(",")[0]))
            except ValueError:
                pass
    alive = _alive((job.local or {}).get("pid", -1))
    stage = status.get("stage", "training")
    if status.get("failed"):
        job.state = f"{stage} failed"
    elif stage == "done":
        job.state = "done" if not job.fetched else "done (downloaded)"
    elif alive:
        job.state = f"{stage} running"
    else:
        job.state = "stopped"
    tail = ""
    try:
        with open(os.path.join(folder, "training.log")) as f:
            tail = f.read()[-400:]
    except OSError:
        pass
    has_best = os.path.exists(os.path.join(folder, "runs", job.name, "best.pt"))
    job.progress = {"step": step, "steps": job.steps, "log": tail, "trained": has_best,
                    "calibrated": os.path.exists(os.path.join(folder, "runs", job.name, "refine_calibration.json"))}
    job.save()
    return job


def fetch_local(job, folder=None):
    import shutil
    src = os.path.join(job.remote_dir, "runs", job.name)
    dest = os.path.join(folder or networks_dir(), job.name)
    os.makedirs(dest, exist_ok=True)
    for name in ("best.pt", "metrics.csv", "refine_calibration.json", "metrics_test.json"):
        if os.path.exists(os.path.join(src, name)):
            shutil.copy2(os.path.join(src, name), os.path.join(dest, name))
    shutil.copy2(os.path.join(job.remote_dir, "config.yaml"), os.path.join(dest, "config.yaml"))
    with open(os.path.join(dest, "network.json"), "w") as f:
        json.dump({"name": job.name, "source": "trained on this computer", "steps": job.steps,
                   "downloaded": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=1)
    job.fetched = dest
    job.note(f"copied to {dest}")
    job.save()
    return dest


def cancel_local(job):
    import signal
    pid = (job.local or {}).get("pid")
    if pid and _alive(pid):
        try:
            if sys.platform == "win32":
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True)
            else:
                os.killpg(os.getpgid(pid), signal.SIGTERM)
        except OSError:
            pass
    job.state = "cancelled"
    job.note("cancelled")
    job.save()
    return job
