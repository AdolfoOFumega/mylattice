"""YAML configuration of a targeted ML inference: system, image, artifacts, training.

A config describes one heterostructure (its primary lattices and the priors of every
parameter), the geometry of the images (pixels and pixel size, targeted to the
experiment), the artifact model, the network and the training schedule. See
examples/ml/nibr2_hopg/nibr2_hopg_stripe_o3.yaml.

Prior specifications (any scalar parameter):
    {fixed: v} | v              fixed value (not inferred)
    {uniform: [lo, hi]}         uniform
    {log_uniform: [lo, hi]}     log-uniform (positive, scale-free)
    {rel: r}                    log-uniform over nominal * [1 - r, 1 + r] (needs a material)

Angles are mylattice `alpha` values in degrees. The reference lattice has a global
angle; every other lattice gives `relative_to: <reference>` and a prior on
alpha - alpha_reference. A commensurate superstructure (CDW) is tied to its parent,
`tie: {to: NbSe2, superstructure: 3x3}` (or `scale`, `angle`): its lattice constant and
angle follow the parent and only its amplitude is inferred.
"""
import copy
import os

import numpy as np
import yaml

from ..lattices import Lattice2D
from ..spectral import HarmonicStructure
from .materials import get_material

# Rotation period (degrees) of the Fourier pattern of every lattice type
ANGLE_PERIODS = {"triangular": 60.0, "honeycomb": 60.0, "honeycomb_r": 60.0, "honeycomb_r2": 60.0,
                 "square": 90.0, "rectangular": 180.0, "stripe": 180.0}

DEFAULT_S_PRIOR = {"log_uniform": [0.01, 3.0]}
DEFAULT_C_PRIOR = {"log_uniform": [0.02, 30.0]}
DEFAULT_BETA_PRIOR = {"log_uniform": [0.05, 8.0]}
DEFAULT_GAMMA_PRIOR = {"log_uniform": [0.05, 20.0]}
COEFFICIENT_MODELS = ("free", "exponential")


class Prior:
    """Prior of one scalar parameter: 'fixed', 'uniform' or 'log_uniform'."""

    def __init__(self, kind, low=None, high=None, value=None):
        self.kind = kind
        self.low = None if low is None else float(low)
        self.high = None if high is None else float(high)
        self.value = None if value is None else float(value)

    @classmethod
    def parse(cls, spec, nominal=None, name="parameter"):
        if isinstance(spec, (int, float)):
            return cls("fixed", value=spec)
        if not isinstance(spec, dict):
            raise ValueError(f"{name}: prior must be a number or a dict, got {spec!r}")
        if "fixed" in spec:
            return cls("fixed", value=spec["fixed"])
        if "uniform" in spec:
            low, high = spec["uniform"]
            if not high > low:
                raise ValueError(f"{name}: uniform prior needs lo < hi, got {spec['uniform']}")
            return cls("uniform", low, high)
        if "log_uniform" in spec:
            low, high = spec["log_uniform"]
            if not (high > low > 0):
                raise ValueError(f"{name}: log_uniform prior needs 0 < lo < hi, got {spec['log_uniform']}")
            return cls("log_uniform", low, high)
        if "rel" in spec:
            if nominal is None:
                raise ValueError(f"{name}: a `rel` prior needs a material with a nominal value")
            r = float(spec["rel"])
            if not 0 < r < 1:
                raise ValueError(f"{name}: rel must be in (0, 1), got {r}")
            return cls("log_uniform", nominal * (1 - r), nominal * (1 + r))
        raise ValueError(f"{name}: unknown prior {spec!r} (use fixed, uniform, log_uniform or rel)")

    @property
    def is_fixed(self):
        return self.kind == "fixed"

    @property
    def is_log(self):
        return self.kind == "log_uniform"

    def bounds(self):
        if self.is_fixed:
            return self.value, self.value
        return self.low, self.high

    def center(self):
        """Value at the centre of the prior (geometric mean for log-uniform)."""
        if self.is_fixed:
            return self.value
        if self.is_log:
            return float(np.sqrt(self.low * self.high))
        return 0.5 * (self.low + self.high)

    def transformed_moments(self):
        """Mean and std of the (log-)transformed variable under the prior (for z-scoring)."""
        if self.is_fixed:
            return (np.log(self.value) if self.is_log else self.value), 1.0
        low, high = (np.log(self.low), np.log(self.high)) if self.is_log else (self.low, self.high)
        return 0.5 * (low + high), (high - low) / np.sqrt(12.0)

    def contains(self, x, margin=0.0):
        """True if x lies inside the prior, at least `margin` (fraction of the range) from the edges."""
        if self.is_fixed:
            return np.isclose(x, self.value)
        if self.is_log:
            low, high, x = np.log(self.low), np.log(self.high), np.log(x)
        else:
            low, high = self.low, self.high
        pad = margin * (high - low)
        return low + pad <= x <= high - pad

    def to_dict(self):
        if self.is_fixed:
            return {"fixed": self.value}
        return {self.kind: [self.low, self.high]}

    def __repr__(self):
        return f"Prior({self.to_dict()})"


class LatticeSpec:
    """One primary lattice: type, priors of its geometry and amplitude."""

    def __init__(self, name, lattice_type, a, angle, amplitude, b=None, relative_to=None,
                 material=None, nominal=None, tie=None):
        self.tie = tie
        self.name = name
        self.lattice_type = lattice_type
        self.a = a
        self.b = b
        self.angle = angle
        self.relative_to = relative_to
        self.amplitude = amplitude
        self.material = material
        self.nominal = nominal or {}

    @property
    def period(self):
        return ANGLE_PERIODS[self.lattice_type]

    @classmethod
    def parse(cls, spec):
        spec = dict(spec)
        name = spec.get("name")
        if not name:
            raise ValueError(f"every lattice needs a name: {spec}")
        nominal, material, lattice_type = {}, None, None
        if "material" in spec:
            entry = get_material(spec["material"])
            material = entry["name"]
            nominal = {k: entry[k] for k in ("a", "b") if k in entry}
            lattice_type = entry["lattice_type"]
        lattice_type = spec.get("type", spec.get("lattice_type", lattice_type))
        if lattice_type is None and "tie" in spec:
            lattice_type = "triangular"                # superstructures default to the hexagonal case
        if lattice_type not in ANGLE_PERIODS:
            raise ValueError(f"{name}: unsupported lattice type {lattice_type!r} "
                             f"(supported: {', '.join(ANGLE_PERIODS)})")
        tie = None
        if "tie" in spec:
            tie = dict(spec["tie"])
            if "to" not in tie:
                raise ValueError(f"{name}: tie needs `to: <parent lattice>`")
            if "superstructure" in tie:
                from .materials import SUPERSTRUCTURES
                entry = SUPERSTRUCTURES[tie["superstructure"]]
                tie.setdefault("scale", entry["scale"])
                tie.setdefault("angle", entry["angle"])
            tie["scale"] = float(tie.get("scale", 1.0))
            tie["angle"] = float(tie.get("angle", 0.0))
        if "a" not in spec and tie is None:
            raise ValueError(f"{name}: missing prior `a`")
        a = Prior.parse(spec.get("a", {"fixed": 1.0}), nominal.get("a"), f"{name}.a")
        b = None
        if lattice_type == "rectangular":
            if "b" not in spec:
                raise ValueError(f"{name}: rectangular lattices need a prior `b`")
            b = Prior.parse(spec["b"], nominal.get("b"), f"{name}.b")
        angle_spec = dict(spec.get("angle", {"uniform": [0.0, ANGLE_PERIODS[lattice_type]]}))
        relative_to = angle_spec.pop("relative_to", None)
        angle = Prior.parse(angle_spec, None, f"{name}.angle")
        amplitude = Prior.parse(spec.get("amplitude", {"fixed": 1.0}), None, f"{name}.amplitude")
        if tie is not None:
            a = Prior("fixed", value=1.0)
            angle = Prior("fixed", value=0.0)
            relative_to = tie["to"]
        return cls(name, lattice_type, a, angle, amplitude, b=b, relative_to=relative_to,
                   material=material, nominal=nominal, tie=tie)

    def template(self, parent=None):
        """Lattice2D with the index structure of this lattice (generic, non-degenerate geometry)."""
        a = self.a.center() if parent is None else self.tie["scale"] * parent.a.center()
        if self.lattice_type == "rectangular":
            return Lattice2D(lattice_type="rectangular", a=a, b=1.1 * a, alpha=0.0)
        return Lattice2D(lattice_type=self.lattice_type, a=a, alpha=0.0)


class SystemSpec:
    """Lattices, orders, self/cross coefficients and transfer (vacuum decay) priors."""

    def __init__(self, order, lattices, reference, s, c, kappa, z, blur, calibration=None, coefficient_model="free",
                 beta=None, gamma=None):
        self.order = order
        self.lattices = lattices
        self.reference = reference
        self.s = s
        self.c = c
        # 'free': one s_n and one c_n per order (Eq. 7). 'exponential': s_n = beta^(n-1)/n!, cross products
        # weighted by gamma beta^(n-1)/prod m_l! (rho = gamma F(sum phi) + (1 - gamma) sum F(phi_l))
        self.coefficient_model = coefficient_model
        self.beta = beta
        self.gamma = gamma
        self.kappa = kappa
        self.z = z
        self.blur = blur
        self.calibration = calibration

    @property
    def names(self):
        return [lattice.name for lattice in self.lattices]

    @property
    def cross_weights(self):
        """Weights of the cross products within an order: 'multinomial' for the exponential law."""
        return "multinomial" if self.coefficient_model == "exponential" else "uniform"

    @property
    def reference_index(self):
        return self.names.index(self.reference)

    def lattice(self, name):
        return self.lattices[self.names.index(name)]

    @classmethod
    def parse(cls, spec):
        order = int(spec.get("order", 3))
        if order < 1:
            raise ValueError("order must be >= 1")
        lattices = [LatticeSpec.parse(item) for item in spec.get("lattices", [])]
        if not lattices:
            raise ValueError("system.lattices is empty")
        names = [lattice.name for lattice in lattices]
        if len(set(names)) != len(names):
            raise ValueError(f"lattice names must be unique: {names}")
        reference = spec.get("reference", names[0])
        if reference not in names:
            raise ValueError(f"reference {reference!r} is not one of the lattices {names}")
        for lattice in lattices:
            if lattice.name == reference:
                if lattice.relative_to is not None:
                    raise ValueError(f"the reference lattice {reference} needs a global angle")
                if not (lattice.amplitude.is_fixed and lattice.amplitude.value == 1.0):
                    raise ValueError(f"the reference lattice {reference} fixes the gauge: amplitude: {{fixed: 1.0}}")
            elif lattice.tie is not None:
                if lattice.tie["to"] not in names or lattice.tie["to"] == lattice.name:
                    raise ValueError(f"{lattice.name}: tie.to must be another lattice")
                parent = lattices[names.index(lattice.tie["to"])]
                if parent.tie is not None:
                    raise ValueError(f"{lattice.name}: ties to tied lattices are not supported")
                if lattice.lattice_type == "rectangular" or parent.lattice_type == "rectangular":
                    raise ValueError(f"{lattice.name}: ties are supported between hexagonal/square lattices only")
            elif lattice.relative_to != reference:
                raise ValueError(f"{lattice.name}: angle needs `relative_to: {reference}`")

        coefficients = spec.get("coefficients", {}) or {}
        # default: the exponential law of the paper (beta, gamma); configs that list per-order s/c keep the free model
        coefficient_model = coefficients.get("model") or ("free" if ("s" in coefficients or "c" in coefficients)
                                                          else "exponential")
        if coefficient_model not in COEFFICIENT_MODELS:
            raise ValueError(f"coefficients.model must be one of {COEFFICIENT_MODELS}, not {coefficient_model!r}")
        beta = gamma = None
        if coefficient_model == "exponential":
            beta = Prior.parse(coefficients.get("beta", DEFAULT_BETA_PRIOR), None, "beta")
            gamma = Prior.parse(coefficients.get("gamma", DEFAULT_GAMMA_PRIOR), None, "gamma")
            for prior, label in ((beta, "beta"), (gamma, "gamma")):
                if (prior.value if prior.is_fixed else prior.low) <= 0:
                    raise ValueError(f"coefficients.{label} must be positive")
        s_specs = coefficients.get("s", {}) or {}
        c_specs = coefficients.get("c", {}) or {}
        s, c = {}, {}
        for n in range(2, order + 1):
            s[n] = Prior.parse(s_specs.get(n, s_specs.get(str(n), DEFAULT_S_PRIOR)), None, f"s{n}")
            c[n] = Prior.parse(c_specs.get(n, c_specs.get(str(n), DEFAULT_C_PRIOR)), None, f"c{n}")

        transfer = spec.get("transfer", {})
        kappa = float(transfer.get("kappa", 1.087))
        z = Prior.parse(transfer.get("z", {"uniform": [0.0, 5.0]}), None, "z")
        blur = Prior.parse(transfer.get("blur_sigma", {"fixed": 0.0}), None, "blur_sigma")
        calibration = spec.get("calibration")
        if calibration is not None and calibration.get("lattice") not in names:
            raise ValueError(f"calibration lattice {calibration.get('lattice')!r} is not one of {names}")
        return cls(order, lattices, reference, s, c, kappa, z, blur, calibration, coefficient_model, beta, gamma)

    def templates(self):
        return [lattice.template(self.lattice(lattice.tie["to"]) if lattice.tie else None)
                for lattice in self.lattices]

    def tied(self):
        """[(index, parent index, scale, angle)] of the tied (commensurate) lattices."""
        names = self.names
        return [(l, names.index(lat.tie["to"]), lat.tie["scale"], lat.tie["angle"])
                for l, lat in enumerate(self.lattices) if lat.tie is not None]

    def structure(self):
        """HarmonicStructure of the stack (independent of the sampled parameters)."""
        return HarmonicStructure.from_lattices(self.templates(), self.order)


class MLConfig:
    """Full configuration (sections: system, image, artifacts, model, train, storage, experiment)."""

    def __init__(self, raw, path=None):
        self.raw = copy.deepcopy(raw)
        self.path = path
        self.base_dir = os.path.dirname(os.path.abspath(path)) if path else os.getcwd()
        self.name = raw.get("name", "mylattice_ml")
        self.seed = int(raw.get("seed", 1))
        self.device = raw.get("device", "auto")
        self.system = SystemSpec.parse(raw.get("system", {}))
        self.image = parse_image(raw.get("image", {}))
        self.artifacts = raw.get("artifacts", {}) or {}
        self.model = raw.get("model", {}) or {}
        self.train = raw.get("train", {}) or {}
        self.storage = raw.get("storage", {}) or {}
        self.experiment = raw.get("experiment", {}) or {}
        self.reference_fit = raw.get("reference_fit")
        self.output = raw.get("output", os.path.join("runs", self.name))

    @property
    def storage_root(self):
        """storage.root with environment variables expanded; the config directory if unset."""
        root = self.storage.get("root")
        if root:
            root = os.path.expandvars(str(root))
            if "$" not in root:
                return root
        return self.base_dir

    def resolve(self, path):
        """Path relative to the storage root (or to the config directory if no root is set)."""
        if path is None:
            return None
        path = os.path.expandvars(str(path))
        if os.path.isabs(path):
            return path
        return os.path.join(self.storage_root, path)


def parse_image(spec):
    """Image geometry, preprocessing and FFT-feature options (with defaults)."""
    image = {
        "pixels": int(spec.get("pixels", 256)),
        "pixel_size": float(spec.get("pixel_size", 0.5)),
        "fast_axis": spec.get("fast_axis", "x"),
        "bandlimit": spec.get("bandlimit", True),
        "preprocess": {"plane_order": 1, "line_level": "median", "clip_sigma": 5.0},
        "fft": {"window": "circular", "alpha": 0.3, "pad": 2, "kmin": 0.10, "kmax": 4.5},
    }
    image["preprocess"].update(spec.get("preprocess", {}) or {})
    image["fft"].update(spec.get("fft", {}) or {})
    if image["fast_axis"] not in ("x", "y"):
        raise ValueError("image.fast_axis must be 'x' or 'y'")
    if isinstance(image["bandlimit"], bool):
        image["bandlimit"] = {"enabled": image["bandlimit"], "taper": [0.85, 1.0]}
    return image


def load_config(path):
    """Read and validate a YAML config file."""
    with open(path) as f:
        raw = yaml.safe_load(f)
    return MLConfig(raw, path=path)
