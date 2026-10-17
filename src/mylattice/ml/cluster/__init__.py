"""
Training of networks on a computer cluster (SSH + Slurm) or on this computer, without PyTorch on this side.

    from mylattice.ml.cluster import load_profiles, SSH, submit, refresh, fetch
    profile = load_profiles()["triton"]
    job = submit(raw_config, profile)            # uploads the config and the code, submits train + calibration
    refresh(job); print(job.state, job.progress)
    fetch(job)                                   # downloads the network into the networks folder

The same from the command line: mylattice-ml cluster test|setup|submit|status|fetch|cancel.
"""
from .profiles import DEFAULT_PROFILES, Profile, load_profiles, profiles_path, save_profiles  # noqa: F401
from .transport import SSH, TransportError  # noqa: F401
from .jobs import Job, cancel, fetch, list_jobs, refresh, setup_environment, submit  # noqa: F401
from .local import start_local  # noqa: F401
