"""Inference tab 'Train a network': configuration from the system and the scan, submission to a cluster (SSH +
Slurm) or to this computer, monitoring and download of the trained network."""
import io
import time

import numpy as np
import panel as pn
import yaml

from ...ml import cluster
from ...ml.builder import PRESETS, cost, training_config
from ..help import info, tip
from ..workers import LatestOnly, Task

LOCAL = "this computer (no cluster)"


def _w(x):
    return x[0] if isinstance(x, pn.Row) else x


class TrainingTab:
    def __init__(self, state, page):
        self.state, self.page = state, page
        self.profiles = {}
        self.where = tip(pn.widgets.Select(name="Train on", options=[], width=260), "train_where")
        self.profiles_text = tip(pn.widgets.TextAreaInput(name="Cluster profiles (YAML)", height=260, width=760),
                                 "train_profiles_yaml")
        self.save_profiles = tip(pn.widgets.Button(name="Save the profiles", button_type="light", width=150),
                                 "train_profiles_yaml")
        _w(self.save_profiles).on_click(self._on_save_profiles)
        self.test = tip(pn.widgets.Button(name="Test the connection", button_type="light", width=170), "train_test")
        self.test.on_click(lambda e: self._run_ssh("test"))
        self.setup = tip(pn.widgets.Button(name="Set up the environment (once)", button_type="light", width=230),
                         "train_bootstrap")
        self.setup.on_click(lambda e: self._run_ssh("setup"))
        self.name = tip(pn.widgets.TextInput(name="Network name", value="", width=230), "train_name")
        self.preset = tip(pn.widgets.Select(name="Training", options={f"{k}: {v['description']}": k
                                                                      for k, v in PRESETS.items()},
                                            value="standard", width=420), "train_preset")
        self.rel_a = tip(pn.widgets.FloatInput(name="lattice constants ± (%)", value=10.0, step=1.0, start=0.5,
                                               end=50.0, width=170), "train_rel_a")
        self.angle = tip(pn.widgets.FloatInput(name="angles ± (°, 0 = any)", value=0.0, step=1.0, start=0.0,
                                               end=90.0, width=170), "train_angle")
        self.fov = tip(pn.widgets.Select(name="Field of view", options=["of the loaded scan",
                                                                        "the scan size of step 1"], width=200),
                       "train_preset")
        self.calibrate = tip(pn.widgets.Checkbox(name="calibrate the uncertainties (recommended)", value=True,
                                                 width=330), "train_calibrate")
        for w in (self.name, self.preset, self.rel_a, self.angle, self.fov):
            _w(w).param.watch(lambda e: self.update_summary(), "value")
        self.summary = pn.pane.Markdown("", sizing_mode="stretch_width")
        self.download = tip(pn.widgets.FileDownload(callback=self._yaml, filename="network.yaml",
                                                    label="Configuration (YAML)", button_type="light", width=200),
                            "train_config_yaml")
        self.submit = tip(pn.widgets.Button(name="Submit the training", button_type="primary", width=190),
                          "train_submit")
        self.submit.on_click(lambda e: self._run_ssh("submit"))
        self.bar = pn.indicators.Progress(value=0, max=100, width=260, visible=False)
        self.status = pn.pane.Markdown("", sizing_mode="stretch_width")
        self.task = Task(self.bar, self.status, buttons=[self.test, self.setup, self.submit])
        self.jobs_table = pn.pane.DataFrame(None, index=False, sizing_mode="stretch_width",
                                            styles={"font-size": "0.9em"})
        self.job = tip(pn.widgets.Select(name="Job", options=[], width=300), "train_jobs")
        self.refresh_button = tip(pn.widgets.Button(name="Refresh", button_type="light", width=100), "train_refresh")
        self.refresh_button.on_click(lambda e: self.refresh_jobs(force=True))
        self.fetch = tip(pn.widgets.Button(name="Download the network", button_type="success", width=190),
                         "train_fetch")
        self.fetch.on_click(lambda e: self._run_ssh("fetch"))
        self.cancel = tip(pn.widgets.Button(name="Cancel the job", button_type="danger", width=140), "train_cancel")
        self.cancel.on_click(lambda e: self._run_ssh("cancel"))
        self.log = pn.pane.Markdown("", sizing_mode="stretch_width",
                                    styles={"font-family": "monospace", "font-size": "0.8em"})
        _w(self.job).param.watch(lambda e: self.show_job(), "value")
        self.jobs_runner = LatestOnly(self._refresh_all, self._show_jobs, lambda err: self._say(f"refresh: {err}"))
        state.param.watch(lambda e: self.update_summary(), ["version", "image"])
        self.load_profiles()
        self.view = pn.Column(
            info("training"),
            pn.pane.Markdown("### Where"),
            pn.Row(self.where, pn.Column(pn.Spacer(height=18), pn.Row(self.test, self.setup))),
            pn.Card(self.profiles_text, self.save_profiles, title="Cluster profiles", collapsed=True, width=800),
            pn.pane.Markdown("### The network"),
            pn.Row(self.name, self.preset),
            pn.Row(self.rel_a, self.angle, self.fov, pn.Column(pn.Spacer(height=24), self.calibrate)),
            self.summary,
            pn.Row(self.download, self.submit, pn.Column(self.bar, self.status)),
            pn.pane.Markdown("### Trainings"),
            self.jobs_table,
            pn.Row(self.job, pn.Column(pn.Spacer(height=18), pn.Row(self.refresh_button, self.fetch, self.cancel))),
            self.log, sizing_mode="stretch_width")
        self.update_summary()
        self.refresh_jobs(force=False)
        if pn.state.curdoc is not None:
            pn.state.add_periodic_callback(lambda: self.refresh_jobs(force=True), period=120_000)

    # .................................................................................... profiles
    def load_profiles(self):
        try:
            self.profiles = cluster.load_profiles()
        except Exception as err:
            self._say(f"**cluster profiles:** {err}")
            self.profiles = {}
        names = list(self.profiles)
        user = [n for n in names if n not in cluster.DEFAULT_PROFILES]
        _w(self.where).options = user + [n for n in names if n not in user] + [LOCAL]
        _w(self.where).value = (user or names or [LOCAL])[0]
        _w(self.profiles_text).value = yaml.safe_dump({n: dict(p) for n, p in self.profiles.items()},
                                                      sort_keys=False, default_flow_style=None)

    def _on_save_profiles(self, event):
        try:
            data = yaml.safe_load(_w(self.profiles_text).value) or {}
            for name, d in data.items():
                cluster.Profile(name, d)                       # validate
            path = cluster.save_profiles(data)
        except Exception as err:
            self._say(f"**not saved:** {err}")
            return
        self._say(f"saved in {path}")
        self.load_profiles()

    def _say(self, text):
        self.status.object = text

    # .................................................................................... configuration
    def config(self):
        s = self.state
        image = s.image if (_w(self.fov).value == "of the loaded scan" and s.image is not None) else None
        name = (_w(self.name).value.strip() or (s.system.name or "network").replace(" ", "_").replace("/", "_")
                + time.strftime("_%Y%m%d"))
        angle = float(_w(self.angle).value) or None
        return training_config(s.system, image=image, size=None if image is not None else s.size,
                               rel_a=float(_w(self.rel_a).value) / 100.0, angle_window=angle,
                               preset=_w(self.preset).value, name=name)

    def update_summary(self):
        try:
            raw = self.config()
        except Exception as err:
            self.summary.object = f"**cannot build the configuration:** {err}"
            return
        lats = []
        for lat in raw["system"]["lattices"]:
            if "tie" in lat:
                lats.append(f"{lat['name']} (superstructure of {lat['tie']['to']})")
            else:
                lo, hi = lat["a"]["log_uniform"]
                lats.append(f"{lat['name']} ({lat['type']}, a {lo:.3f}–{hi:.3f} Å)")
        im = raw["image"]
        source = "scan" if (_w(self.fov).value == "of the loaded scan" and self.state.image is not None) else "step 1"
        try:
            n_keys = cost(raw)
        except Exception:
            n_keys = "?"
        self.summary.object = (
            f"**{raw['name']}**: {', '.join(lats)}; order {raw['system']['order']}; field of view "
            f"{im['pixels'] * im['pixel_size'] / 10:.2f} nm ({source}), {im['pixels']} px; {raw['train']['steps']} "
            f"training steps ({raw['model']['preset']} network); {n_keys} harmonic components. The trained network "
            f"analyses scans of this field of view (larger scans: their central region).")
        from ...fitting import unresolved_layers
        missing = unresolved_layers(self.state.system, float(im["pixel_size"]))
        if missing:
            names = ", ".join(f"{n} (|g1| = {q:.2f} 1/Å)" for n, q in missing)
            self.summary.object += (
                f"\n\n⚠ With pixels of {im['pixel_size']:.2f} Å the network cannot see the first-order peaks of "
                f"{names}: it would learn these lattices only through the moiré. Choose a smaller field of view "
                f"(below {im['pixels'] * 0.95 * np.pi / max(q for _, q in missing) / 10:.1f} nm at "
                f"{im['pixels']} px).")

    def _yaml(self):
        try:
            text = yaml.safe_dump(self.config(), sort_keys=False)
        except Exception as err:
            text = f"# cannot build the configuration: {err}\n"
        return io.BytesIO(("# mylattice network configuration (GUI)\n" + text).encode())

    # .................................................................................... actions
    def _run_ssh(self, action):
        where = _w(self.where).value
        job_name = _w(self.job).value
        jobs = {j.id: j for j in cluster.list_jobs()}
        if action in ("fetch", "cancel") and job_name not in jobs:
            self._say("choose a job first")
            return
        if action in ("test", "setup") and where == LOCAL:
            self._say("nothing to test: the training runs in a background process of this computer")
            return
        try:
            raw = self.config() if action == "submit" else None
        except Exception as err:
            self._say(f"**cannot build the configuration:** {err}")
            return
        profile = self.profiles.get(where)
        calibrate = bool(_w(self.calibrate).value)
        pilot = raw is not None and _w(self.preset).value == "pilot"

        def work(progress, cancel):
            if action == "test":
                return "connection OK: " + cluster.SSH.from_profile(profile).test().replace("\n", " · ")
            if action == "setup":
                job = cluster.setup_environment(profile, log=lambda m: None)
                return f"environment setup submitted as Slurm job {job} (a few minutes); then submit trainings"
            if action == "submit":
                if where == LOCAL:
                    job = cluster.start_local(raw, calibrate=calibrate, log=lambda m: None)
                else:
                    job = cluster.submit(raw, profile, calibrate=calibrate,
                                         bench=dict(cluster.jobs.PILOT_BENCH) if pilot else None,
                                         eval_n=1024 if pilot else 8192, log=lambda m: None)
                return job.messages[-1]
            if action == "fetch":
                return "downloaded to " + cluster.fetch(jobs[job_name], log=lambda m: None)
            if action == "cancel":
                cluster.cancel(jobs[job_name])
                return "cancelled"

        def done(message):
            self._say(message)
            self.refresh_jobs(force=False)
            if action == "fetch":
                self.page.network.scan()
        self.task.start(work, done, label=f"{action}…")

    # .................................................................................... jobs
    def refresh_jobs(self, force=False):
        self.jobs_runner.submit(force)

    def _refresh_all(self, force):
        jobs = cluster.list_jobs()
        if force:
            for job in jobs:
                if job.state and job.state.startswith(("done", "cancelled", "training failed", "failed")):
                    continue
                try:
                    cluster.refresh(job, self.profiles)
                except Exception as err:
                    job.progress = dict(job.progress or {}, log=f"could not refresh: {err}")
        return jobs

    def _show_jobs(self, jobs):
        import pandas as pd
        self._jobs = {j.id: j for j in jobs}
        rows = []
        for j in jobs:
            p = j.progress or {}
            parts = [f"step {p['step']}/{p['steps']}"] if p.get("step") is not None else []
            if p.get("bundles") and (p.get("trained") or p.get("bundles_done")):
                parts.append(f"calibration {p.get('bundles_done', 0)}/{p['bundles']}")
            prog = "; ".join(parts)
            rows.append({"network": j.name, "where": j.profile, "state": j.state, "progress": prog,
                         "submitted": j.submitted})
        self.jobs_table.object = pd.DataFrame(rows) if rows else None
        w = _w(self.job)
        w.options = {f"{j.name} ({j.state})": j.id for j in jobs}
        if jobs and w.value not in self._jobs:
            w.value = jobs[0].id
        self.show_job()

    def show_job(self):
        job = getattr(self, "_jobs", {}).get(_w(self.job).value)
        if job is None:
            self.log.object = ""
            return
        p = job.progress or {}
        lines = [f"**{job.name}** on {job.profile}: {job.state}  ", f"folder: `{job.remote_dir}`  "]
        lines += [f"- {m}" for m in job.messages[-5:]]
        if p.get("log"):
            lines.append("\n```\n" + p["log"].strip() + "\n```")
        self.log.object = "\n".join(lines)
