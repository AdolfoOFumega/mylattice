"""Cluster profiles: where and how to run the training (kept in clusters.yaml in the user configuration folder)."""
import copy
import os

import yaml

# Aalto University's Triton cluster (https://scicomp.aalto.fi/triton/). The environment is created in your work
# folder by "set up the environment" (a short Slurm job); adapt the folders if you keep yours elsewhere.
DEFAULT_PROFILES = {
    "triton": {
        "description": "Aalto Triton (Slurm; GPUs H100/A100/H200)",
        "host": "triton.aalto.fi",
        "user": "",
        "proxy_jump": "",
        "remote_root": "$WRKDIR/mylattice",
        "setup": ["module load mamba/2025.1 triton/2025.1-gcc gcc/13.3.0",
                  "source activate $WRKDIR/mylattice-env"],
        "create_env": ["module load mamba/2025.1",
                       "mamba create -y -p $WRKDIR/mylattice-env python=3.12 numpy scipy matplotlib pyyaml pillow",
                       "source activate $WRKDIR/mylattice-env",
                       "pip install torch --index-url https://download.pytorch.org/whl/cu128"],
        "python": "python",
        "upload_code": True,
        "gpu": {"partition": "gpu-h100-80g,gpu-a100-80g,gpu-h200-141g-short", "gpus": 1, "cpus": 4, "mem": "32G",
                "time": "12:00:00"},
        "cpu": {"partition": "batch-milan,batch-csl,batch-skl,batch-hsw", "cpus": 4, "mem": "8G",
                "time": "06:00:00"},
        "bundles": 8, "bundle_images": 32, "max_parallel_bundles": 8, "poll_seconds": 120,
        "max_gb": 20, "max_files": 2000,
    },
    "generic-slurm": {
        "description": "Any Slurm cluster reachable with SSH: edit the host, the folders, the setup lines and the "
                       "partitions",
        "host": "login.example.org", "user": "", "proxy_jump": "",
        "remote_root": "$HOME/mylattice",
        "setup": ["source $HOME/mylattice-env/bin/activate"],
        "create_env": ["python3 -m venv $HOME/mylattice-env", "source $HOME/mylattice-env/bin/activate",
                       "pip install numpy scipy matplotlib pyyaml pillow torch"],
        "python": "python", "upload_code": True,
        "gpu": {"partition": "gpu", "gpus": 1, "cpus": 4, "mem": "32G", "time": "12:00:00"},
        "cpu": {"partition": "cpu", "cpus": 4, "mem": "8G", "time": "06:00:00"},
        "bundles": 8, "bundle_images": 32, "max_parallel_bundles": 8, "poll_seconds": 120,
        "max_gb": 20, "max_files": 2000,
    },
}

KEYS = set(DEFAULT_PROFILES["triton"])


class Profile(dict):
    """A cluster profile (dict with the keys of DEFAULT_PROFILES['triton']) and its name."""

    def __init__(self, name, data):
        unknown = set(data) - KEYS
        if unknown:
            raise ValueError(f"cluster profile {name!r}: unknown key(s) {sorted(unknown)}; allowed: {sorted(KEYS)}")
        merged = copy.deepcopy(DEFAULT_PROFILES["generic-slurm"])
        merged.update(copy.deepcopy(data))
        for part in ("gpu", "cpu"):
            base = copy.deepcopy(DEFAULT_PROFILES["generic-slurm"][part])
            base.update(data.get(part, {}))
            merged[part] = base
        super().__init__(merged)
        self.name = name
        if not self["host"]:
            raise ValueError(f"cluster profile {name!r}: give the host name")

    @property
    def target(self):
        return f"{self['user']}@{self['host']}" if self.get("user") else self["host"]


def profiles_path():
    try:
        from platformdirs import user_config_dir
        folder = user_config_dir("mylattice", appauthor=False)
    except ImportError:                                       # pragma: no cover
        folder = os.path.join(os.path.expanduser("~"), ".mylattice")
    return os.path.join(folder, "clusters.yaml")


def load_profiles(path=None):
    """{name: Profile}: the presets, replaced or extended by the user's clusters.yaml."""
    data = copy.deepcopy(DEFAULT_PROFILES)
    path = path or profiles_path()
    if os.path.exists(path):
        with open(path) as f:
            user = yaml.safe_load(f) or {}
        if not isinstance(user, dict):
            raise ValueError(f"{path}: expected a mapping of profile names to settings")
        data.update(user)
    return {name: Profile(name, d) for name, d in data.items()}


def save_profiles(profiles, path=None):
    """Write the profiles (dicts or Profile objects) to clusters.yaml; returns the path."""
    path = path or profiles_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plain = {name: dict(p) for name, p in profiles.items()}
    with open(path, "w") as f:
        f.write("# mylattice cluster profiles (see docs/gui.md, 'Training on a cluster')\n")
        yaml.safe_dump(plain, f, sort_keys=False, default_flow_style=None)
    return path
