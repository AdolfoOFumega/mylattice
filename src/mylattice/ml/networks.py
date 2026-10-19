"""
Trained networks available on this computer, and whether they fit an image and a system (no torch needed).

    from mylattice.ml.networks import scan, check
    for info in scan():                                   # default folders, see default_folders()
        print(info, check(info, image=my_image, system=my_system))

A network folder is either a release (a manifest.json next to NAME.yaml configs and runs/NAME/best.pt, as the
networks of the paper) or a training run (config.yaml + best.pt, written by `mylattice-ml train`, or a network
downloaded from a cluster by the GUI). Scanning reads only the YAML/JSON files: checkpoints are loaded (unpickled)
only when a network is used, so only use networks from sources you trust (verify() checks a release checksum).
"""
import hashlib
import itertools
import json
import os

import yaml

from .config import MLConfig

CHECKPOINT = "best.pt"
CALIBRATION = "refine_calibration.json"


def user_networks_folder():
    """Folder where the GUI keeps trained or downloaded networks (created on demand)."""
    try:
        from platformdirs import user_data_dir
        base = user_data_dir("mylattice", appauthor=False)
    except ImportError:                                      # pragma: no cover
        base = os.path.join(os.path.expanduser("~"), ".mylattice")
    return os.path.join(base, "networks")


SHORT_TRAINING = 10000                                     # fewer steps: a test of the training chain (pilot)


def documents_networks_folder():
    """Folder in the documents of the user where networks can be put by hand (e.g. the unpacked networks of the
    paper): Documents/mylattice/networks on Linux, Windows and macOS. Searched by default, not created."""
    try:
        from platformdirs import user_documents_dir
        base = user_documents_dir()
    except ImportError:                                      # pragma: no cover
        base = os.path.join(os.path.expanduser("~"), "Documents")
    return os.path.join(base, "mylattice", "networks")


def default_folders(environment=True):
    """Folders searched for networks: Documents/mylattice/networks (networks put there by hand), the folder of
    the networks trained or downloaded by the GUI, $MYLATTICE_NETWORKS (several separated by os.pathsep;
    environment=False leaves them out) and examples/paper/ml of a source checkout (when it exists)."""
    folders = [documents_networks_folder(), user_networks_folder()]
    env = os.environ.get("MYLATTICE_NETWORKS") if environment else None
    if env:
        folders += [f for f in env.split(os.pathsep) if f]
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    checkout = os.path.join(here, "examples", "paper", "ml")
    if os.path.isdir(checkout):                              # not for an installed package (site-packages)
        folders.append(checkout)
    return folders


class NetworkInfo:
    """Description of a trained network read from its files (the checkpoint itself is not opened)."""

    def __init__(self, name, config_path, checkpoint, raw, source, sha256=None, steps=None, fingerprint=None,
                 validation=None):
        self.name = name
        self.config_path = config_path
        self.checkpoint = checkpoint
        self.raw = raw
        self.source = source
        self.sha256 = sha256
        self.steps = steps
        self._fingerprint = fingerprint
        self.validation = validation or {}
        self._config = None

    @property
    def config(self):
        if self._config is None:
            self._config = MLConfig(self.raw, path=self.config_path)
        return self._config

    @property
    def folder(self):
        return os.path.dirname(self.checkpoint)

    @property
    def calibration(self):
        """Path of refine_calibration.json next to the checkpoint, or None."""
        path = os.path.join(self.folder, CALIBRATION)
        return path if os.path.exists(path) else None

    @property
    def pixels(self):
        return int(self.raw["image"]["pixels"])

    @property
    def pixel_size(self):
        return float(self.raw["image"]["pixel_size"])

    @property
    def field_of_view(self):
        return self.pixels * self.pixel_size

    @property
    def kmax(self):
        return float(self.raw["image"].get("fft", {}).get("kmax", 4.5))

    @property
    def lattices(self):
        """[(name, type, parent name or None)] of the primary lattices."""
        return [(lat.name, lat.lattice_type, lat.tie["to"] if lat.tie else None) for lat in self.config.system.lattices]

    @property
    def order(self):
        return self.config.system.order

    @property
    def fingerprint(self):
        if self._fingerprint is None:
            system = self.config.system
            weights = system.cross_weights
            self._fingerprint = system.structure().fingerprint() + ("" if weights == "uniform" else f"-{weights}")
        return self._fingerprint

    @property
    def short_training(self):
        """True for a test of the training chain (pilot preset): its estimates are not accurate."""
        return self.steps is not None and int(self.steps) < SHORT_TRAINING

    def summary(self):
        lats = ", ".join(f"{n} ({t}{', tied to ' + p if p else ''})" for n, t, p in self.lattices)
        text = (f"{self.name}: {lats}; order {self.order}; field of view {self.field_of_view:.1f} A "
                f"({self.pixels} px x {self.pixel_size:.4f} A); "
                f"{'calibrated uncertainties' if self.calibration else 'no refinement calibration'}")
        if self.short_training:
            text += f"; only {self.steps} training steps (a test of the training chain: not accurate)"
        return text

    def __repr__(self):
        return f"NetworkInfo({self.name!r}, {self.field_of_view:.1f} A, {self.source})"


def _read_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def scan(folders=None):
    """NetworkInfo of every network found in the folders (default: default_folders()), without loading them.
    A release (manifest.json) is found in a folder or in its subfolders (e.g. an unpacked zip in its own folder)."""
    found, seen = [], set()
    for folder in folders or default_folders():
        if not folder or not os.path.isdir(folder):
            continue
        releases = [folder] + [os.path.join(folder, d) for d in sorted(os.listdir(folder))
                               if not d.startswith(".") and os.path.isdir(os.path.join(folder, d))]
        for release in releases:
            manifest = os.path.join(release, "manifest.json")
            if not os.path.exists(manifest):
                continue
            with open(manifest) as f:
                entries = json.load(f).get("networks", [])
            for e in entries:
                ckpt = os.path.join(release, e["file"])
                cfg = os.path.join(release, e["config"])
                if os.path.exists(ckpt) and os.path.exists(cfg) and os.path.abspath(ckpt) not in seen:
                    seen.add(os.path.abspath(ckpt))
                    found.append(NetworkInfo(e["name"], cfg, ckpt, _read_yaml(cfg), "release", e.get("sha256"),
                                             e.get("training_steps"), e.get("fingerprint"), e.get("validation")))
        for root, dirs, files in os.walk(folder):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            if CHECKPOINT in files and "config.yaml" in files:
                ckpt = os.path.join(root, CHECKPOINT)
                if os.path.abspath(ckpt) in seen:
                    continue
                seen.add(os.path.abspath(ckpt))
                meta = {}
                if os.path.exists(os.path.join(root, "network.json")):
                    with open(os.path.join(root, "network.json")) as f:
                        meta = json.load(f)
                raw = _read_yaml(os.path.join(root, "config.yaml"))
                found.append(NetworkInfo(meta.get("name", raw.get("name", os.path.basename(root))),
                                         os.path.join(root, "config.yaml"), ckpt, raw,
                                         meta.get("source", "training run"), meta.get("sha256"), meta.get("steps"),
                                         meta.get("fingerprint"), meta.get("validation")))
    return found


def verify(info, chunk=1 << 20):
    """True if the checkpoint matches its recorded SHA-256 (None if no checksum is recorded)."""
    if not info.sha256:
        return None
    h = hashlib.sha256()
    with open(info.checkpoint, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest() == info.sha256


class Compatibility:
    """Result of check(): level 'ok', 'warning' or 'error', readable messages, and the layer-name mapping."""

    LEVELS = ("ok", "warning", "error")

    def __init__(self):
        self.level = "ok"
        self.messages = []
        self.mapping = None

    def add(self, level, message):
        if self.LEVELS.index(level) > self.LEVELS.index(self.level):
            self.level = level
        self.messages.append((level, message))

    @property
    def usable(self):
        return self.level != "error"

    def __str__(self):
        return f"{self.level}: " + "; ".join(m for _, m in self.messages) if self.messages else "ok"


def _system_fingerprint(system, order_layers):
    from .builder import training_config
    reordered = system.copy()
    reordered.layers = [system.layer(n) for n in order_layers]
    raw = training_config(reordered, size=100.0, pixels=64)
    cfg = MLConfig(raw).system
    weights = cfg.cross_weights
    return cfg.structure().fingerprint() + ("" if weights == "uniform" else f"-{weights}")


def check(info, image=None, system=None):
    """
    Whether a network can be used for an image (STMImage) and a system (Heterostructure).

    Errors: the image is smaller than the field of view of the network; the system has different lattice types or
    order. Warnings: coarser pixels than the network, values of the system outside the priors of the network, no
    refinement calibration. The mapping network lattice -> system layer is in .mapping.
    """
    out = Compatibility()
    if image is not None:
        h, w = image.size
        fov = info.field_of_view
        if min(h, w) < fov * 0.999:
            out.add("error", f"the image is {min(h, w):.1f} A wide, smaller than the field of view of the network "
                             f"({fov:.1f} A): train a network for this image or refine from your system")
        elif min(h, w) > 1.02 * fov:
            out.add("ok", f"the network uses a {fov:.1f} A region of the {min(h, w):.1f} A image (centre by default)")
        if image.dx > 1.05 * info.pixel_size:
            out.add("warning", f"the image pixels ({image.dx:.3f} A) are coarser than those of the network "
                               f"({info.pixel_size:.3f} A)")
        import math
        if math.pi / image.dx < info.kmax:
            out.add("warning", f"the image resolves |k| up to {math.pi / image.dx:.2f} 1/A, less than the range of the "
                               f"network ({info.kmax:.2f} 1/A)")
    if system is not None:
        net_lats = info.lattices
        if len(net_lats) != len(system.layers):
            out.add("error", f"the network has {len(net_lats)} lattices ({', '.join(n for n, _, _ in net_lats)}), "
                             f"the system {len(system.layers)}")
        elif info.order != system.order:
            out.add("warning", f"the network uses order {info.order}, the system {system.order} (the network's order "
                               f"is used)")
        if len(net_lats) == len(system.layers):
            names = [l.name for l in system.layers]
            mapping = None
            for perm in itertools.permutations(names):
                if any(system.layer(p).lattice_type != t for p, (_, t, _) in zip(perm, net_lats)):
                    continue
                try:
                    probe = system.copy(order=info.order)
                    if _system_fingerprint(probe, perm) == info.fingerprint:
                        mapping = dict(zip([n for n, _, _ in net_lats], perm))
                        break
                except ValueError:
                    continue
            if mapping is None:
                out.add("error", "the lattice types of the system do not match those of the network ("
                        + ", ".join(f"{n}: {t}" for n, t, _ in net_lats) + ")")
            else:
                out.mapping = mapping
                renamed = {k: v for k, v in mapping.items() if k != v}
                if renamed:
                    out.add("ok", "layers matched as " + ", ".join(f"{k} = {v}" for k, v in renamed.items()))
                for lat in info.config.system.lattices:
                    layer = system.layer(mapping[lat.name])
                    if (lat.tie is None) != (layer.tie is None):
                        out.add("warning", f"{lat.name}: tied to its parent in "
                                           f"{'the network' if lat.tie else 'the system'} only")
                    if lat.tie is None and layer.tie is None:
                        a, b, _ = system.geometry(layer)
                        low, high = lat.a.bounds() if not lat.a.is_fixed else (lat.a.value, lat.a.value)
                        if not (low * 0.999 <= a <= high * 1.001):
                            out.add("warning", f"{lat.name}: a = {a:.4g} A of the system is outside the network's "
                                               f"prior [{low:.4g}, {high:.4g}] A")
    if not info.calibration:
        out.add("warning", "no refine_calibration.json: refined uncertainties are lower bounds")
    return out


def nominal_system(info):
    """A Heterostructure with the lattices of a network (centres of its priors): matches the network."""
    from ..heterostructure import Heterostructure, Layer
    cfg = info.config.system
    layers = []
    for lat in cfg.lattices:
        A = lat.amplitude.center() if not lat.amplitude.is_fixed else lat.amplitude.value
        if lat.tie is not None:
            layers.append(Layer.superstructure(lat.tie["to"], scale=lat.tie["scale"], rotation=lat.tie["angle"],
                                               amplitude=float(A), name=lat.name, lattice_type=lat.lattice_type))
            continue
        a = lat.a.center() if not lat.a.is_fixed else lat.a.value
        b = (lat.b.center() if not lat.b.is_fixed else lat.b.value) if lat.b is not None else None
        angle = lat.angle.center() if not lat.angle.is_fixed else lat.angle.value
        layers.append(Layer(lat.name, lat.lattice_type, a=float(a), b=None if b is None else float(b),
                            angle=float(angle), amplitude=float(A), material=lat.material))
    ref = cfg.lattices[cfg.reference_index].name
    for layer in layers:                                    # relative angle priors are relative to the reference
        spec = next(l for l in cfg.lattices if l.name == layer.name)
        if spec.relative_to and spec.tie is None and layer.name != ref:
            layer.angle += next(l for l in layers if l.name == ref).angle
    beta = cfg.beta.center() if cfg.beta is not None and not cfg.beta.is_fixed else 1.0
    gamma = cfg.gamma.center() if cfg.gamma is not None and not cfg.gamma.is_fixed else 1.0
    z = cfg.z.center() if not cfg.z.is_fixed else cfg.z.value
    return Heterostructure(layers, order=cfg.order, beta=float(beta), gamma=float(gamma), z=float(z),
                           name=info.name)
