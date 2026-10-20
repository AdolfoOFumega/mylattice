"""
Heterostructures in the notation of the paper.

A heterostructure is a list of primary lattices (`Layer`: atomic lattices, charge density waves, stripe orders),
each with a lattice constant, an orientation and an amplitude A_l, plus four model parameters:

    order   N      highest order of the products of the primary fields
    beta           strength of the nonlinear response (sets how fast the higher orders decrease)
    gamma          coupling: weight of the cross (moire) contributions relative to the self ones
    z              effective tip-sample distance of the vacuum decay of every Fourier component (Angstrom)

The density is (paper, Eq. 7)

    phi(r) = sum_{n=1..N} beta^(n-1)/n! [S_n(r) + gamma C_n(r)],

with S_n the self and C_n the cross products of the primary fields phi_l of Eq. (3), and every Fourier component
attenuated by the vacuum decay D(|q|) of its true wavevector.

Typical use:

    from mylattice import Layer, Heterostructure
    system = Heterostructure([Layer.from_material("graphite", name="HOPG", angle=11.2, amplitude=0.4),
                              Layer.from_material("NiBr2", a=3.36, angle=6.6)],
                             order=3, beta=1.0, gamma=1.0, z=2.0)
    print(system.summary())                       # twist angles, moire periods
    sim = system.simulate(size=100, pixels=256)   # STM-like image (Simulation)
    sim.plot(); sim.save("my_simulation")         # figure, image, FFT and table of harmonics
    print(system.harmonics().to_text(20))         # strongest Fourier peaks with their order and origin

The same system can be written to / read from a YAML or JSON "system file" (`save`, `from_file`), and built from
the result of the machine-learning inference (`from_fit`).
"""
import copy
import json
import math
import os

import numpy as np

from .lattices import Lattice2D, MultiLattice
from .materials import SUPERSTRUCTURES, get_material
from .spectral import Spectrum, decay_constant, exponential_coefficients

LATTICE_TYPES = ("triangular", "honeycomb", "square", "rectangular", "stripe")
LAYER_KEYS = ("name", "material", "type", "a", "b", "angle", "amplitude", "superstructure_of", "kind", "scale",
              "rotation", "mirror")
SYSTEM_KEYS = ("name", "layers", "model", "image", "shifts", "drift", "_note")


def _number(value, what, layer=None):
    """float(value) with a readable error (e.g. a decimal comma in a system file)."""
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        where = f"layer {layer!r}: " if layer else ""
        raise ValueError(f"{where}{what} = {value!r} is not a number (use a decimal point, e.g. 3.36)") from None


def _short(x):
    """Float rounded to 7 significant digits for the system files."""
    return float(f"{x:.7g}")


def _num(x):
    """Float written with 10 significant digits for generated scripts."""
    return repr(float(f"{float(x):.10g}"))
# rotation period of each lattice type (degrees): angles are equivalent modulo this period
ANGLE_PERIOD = {"triangular": 60.0, "honeycomb": 60.0, "square": 90.0, "rectangular": 180.0, "stripe": 180.0}


class Layer:
    """
    One primary lattice of a heterostructure (paper, Eq. 3).

    Parameters
    ----------
    name : str
        Label used in tables and plots (e.g. 'HOPG', 'NiBr2', 'CDW').
    lattice_type : str
        'triangular', 'honeycomb', 'square', 'rectangular' (a x b) or 'stripe' (a one-dimensional modulation of
        period a, e.g. a stripe order or a unidirectional CDW).
    a : float
        Lattice constant (stripe: period) in Angstrom.
    b : float, optional
        Second lattice constant of a rectangular lattice.
    angle : float
        Orientation in degrees (counterclockwise rotation of the lattice vectors from the x axis of the image).
    amplitude : float
        Amplitude A_l of the primary field: how strongly this lattice shows up in the measured signal.
    material : str, optional
        Name in the materials database (informative; see Layer.from_material).
    tie : dict, optional
        Commensurate superstructure of another layer: {'to': parent name, 'scale': a/a_parent,
        'rotation': angle - angle_parent (degrees)}. Its lattice constant and angle then follow the parent (use
        Layer.superstructure).
    """

    def __init__(self, name, lattice_type="triangular", a=None, b=None, angle=0.0, amplitude=1.0, material=None,
                 tie=None):
        lattice_type = str(lattice_type).lower()
        a, b = _number(a, "a", name), _number(b, "b", name)
        angle, amplitude = _number(angle, "angle", name), _number(amplitude, "amplitude", name)
        if lattice_type not in LATTICE_TYPES:
            raise ValueError(f"Layer {name!r}: unknown lattice type {lattice_type!r}; choose one of "
                             f"{', '.join(LATTICE_TYPES)}")
        if tie is None and a is None:
            raise ValueError(f"Layer {name!r}: give the lattice constant a (Angstrom), a material or a superstructure")
        if a is not None and a <= 0:
            raise ValueError(f"Layer {name!r}: the lattice constant must be positive")
        if amplitude < 0:
            raise ValueError(f"Layer {name!r}: the amplitude must be >= 0")
        self.name = str(name)
        self.lattice_type = lattice_type
        self.a = None if a is None else float(a)
        self.b = None if b is None else float(b)
        if self.lattice_type == "rectangular" and self.b is None and tie is None:
            raise ValueError(f"Layer {name!r}: a rectangular lattice needs b")
        self.angle = float(angle)
        self.amplitude = float(amplitude)
        self.material = material
        self.tie = None if tie is None else {"to": str(tie["to"]), "scale": float(tie.get("scale", 1.0)),
                                             "rotation": float(tie.get("rotation", tie.get("angle", 0.0)))}

    @classmethod
    def from_material(cls, material, name=None, angle=0.0, amplitude=1.0, a=None, b=None):
        """
        Layer of a material of the database (see mylattice.materials.MATERIALS or `mylattice materials`).

        The nominal lattice constant of the database can be overridden with `a` (and `b`), e.g. with the value
        measured in your image (scanner calibration, strain).
        """
        from .materials import ALIASES
        entry = get_material(material)
        if name is None:                      # the name as written (NbSe2 stays NbSe2, not its entry NbSe2-1H)
            name = next((alias for alias in ALIASES if alias.lower() == str(material).lower()), entry["name"])
        return cls(name, entry["lattice_type"], a=entry["a"] if a is None else a,
                   b=(entry.get("b") if b is None else b), angle=angle, amplitude=amplitude, material=entry["name"])

    @classmethod
    def stripe(cls, period, angle=0.0, amplitude=1.0, name="stripe"):
        """One-dimensional modulation of the given period (Angstrom); angle = direction of its wavevector."""
        return cls(name, "stripe", a=period, angle=angle, amplitude=amplitude)

    @classmethod
    def superstructure(cls, of, kind=None, scale=None, rotation=None, amplitude=1.0, name=None,
                       lattice_type="triangular", mirror=False):
        """
        Commensurate superstructure (e.g. a CDW) of another layer, whose geometry follows the parent.

        Parameters
        ----------
        of : Layer or str
            Parent layer (or its name).
        kind : str, optional
            '2x2', '3x3', '4x4', 'sqrt3', 'sqrt7' or 'sqrt13' (e.g. the star-of-David CDW of 1T-TaS2/TaSe2).
        scale, rotation : float, optional
            Instead of kind: a / a_parent and angle - angle_parent (degrees).
        mirror : bool
            Opposite chirality (rotation -> -rotation), for the chiral sqrt7 and sqrt13 superstructures.
        """
        parent = of.name if isinstance(of, Layer) else str(of)
        if kind is not None:
            if kind not in SUPERSTRUCTURES:
                raise ValueError(f"Unknown superstructure {kind!r}; known: {', '.join(SUPERSTRUCTURES)}")
            scale = SUPERSTRUCTURES[kind]["scale"] if scale is None else scale
            rotation = SUPERSTRUCTURES[kind]["angle"] if rotation is None else rotation
        if scale is None:
            raise ValueError("give kind= or scale= (and rotation=)")
        rotation = float(rotation or 0.0) * (-1.0 if mirror else 1.0)
        return cls(name or f"{parent}_{kind or 'superstructure'}", lattice_type, amplitude=amplitude,
                   tie={"to": parent, "scale": scale, "rotation": rotation})

    def to_dict(self):
        out = {"name": self.name, "type": self.lattice_type}
        if self.material:
            out["material"] = self.material
        if self.tie is not None:
            out["superstructure_of"] = self.tie["to"]
            out["scale"] = self.tie["scale"]
            out["rotation"] = self.tie["rotation"]
        else:
            out["a"] = _short(self.a)
            if self.b is not None:
                out["b"] = _short(self.b)
            out["angle"] = _short(self.angle)
        out["amplitude"] = _short(self.amplitude)
        return out

    @classmethod
    def from_dict(cls, d):
        """Layer from an entry of a system file (see docs/system_file.md)."""
        d = dict(d)
        name = d.get("name") or d.get("material")
        if not name:
            raise ValueError(f"layer entry {d}: give a name (or a material)")
        unknown = sorted(set(d) - set(LAYER_KEYS), key=str)
        if unknown:
            hint = (" (a decimal comma? write 3.36, not 3,36)" if any(isinstance(k, (int, float)) for k in unknown)
                    else "")
            raise ValueError(f"layer {name!r}: unknown key(s) {unknown}{hint}; allowed: {', '.join(LAYER_KEYS)}")
        amplitude = _number(d.get("amplitude", 1.0), "amplitude", name)
        if "superstructure_of" in d:
            return cls.superstructure(d["superstructure_of"], kind=d.get("kind"), scale=d.get("scale"),
                                      rotation=d.get("rotation"), amplitude=amplitude, name=name,
                                      lattice_type=d.get("type", "triangular"), mirror=bool(d.get("mirror", False)))
        if "material" in d:
            layer = cls.from_material(d["material"], name=name, angle=_number(d.get("angle", 0.0), "angle", name),
                                      amplitude=amplitude, a=d.get("a"), b=d.get("b"))
            if "type" in d and d["type"] != layer.lattice_type:
                layer.lattice_type = str(d["type"]).lower()
            return layer
        return cls(name, d.get("type", "triangular"), a=d.get("a"), b=d.get("b"), angle=float(d.get("angle", 0.0)),
                   amplitude=amplitude)

    def __repr__(self):
        if self.tie is not None:
            return (f"Layer({self.name!r}, superstructure of {self.tie['to']!r}: scale {self.tie['scale']:.4g}, "
                    f"rotation {self.tie['rotation']:.4g} deg, A={self.amplitude:.4g})")
        b = f", b={self.b:.4g}" if self.b is not None else ""
        return (f"Layer({self.name!r}, {self.lattice_type}, a={self.a:.4g}{b}, angle={self.angle:.4g} deg, "
                f"A={self.amplitude:.4g})")


class Heterostructure:
    """
    Primary lattices plus the parameters of the high-order model (paper, Eqs. 3-8).

    Parameters
    ----------
    layers : list of Layer
    order : int
        Truncation order N of the expansion (3 is enough for most moire patterns; 4-5 for weak high-order
        satellites).
    beta : float
        Nonlinearity: the weight of order n is beta^(n-1)/n!. Only beta * A_l matters (images are normalized), so
        beta is meaningful together with the amplitudes.
    gamma : float
        Coupling of the cross contributions: 1 = one common nonlinear response of the total field, > 1 enhanced
        interference between the lattices, < 1 partly separate channels, 0 = no moire modulations.
    z : float
        Effective tip-sample distance (Angstrom) of the vacuum decay; 0 switches it off. Larger z damps the
        short-period (large-q) components, e.g. the atomic lattices, more than the moire patterns.
    work_function : float
        Barrier height (eV) that sets the decay constant kappa = 0.512 sqrt(phi) 1/Angstrom.
    shifts : array (L, 2), optional
        Translation of every layer in fractional coordinates of its lattice (registry). Only changes the real-
        space image, not the positions or intensities of the Fourier peaks.
    drift : (e1, e2), optional
        Linear scan distortion r_sample = M r_image with M = [[1 + e1, e2], [e2, 1 - e1]].
    name : str
    """

    def __init__(self, layers, order=3, beta=1.0, gamma=1.0, z=0.0, work_function=4.5, shifts=None, drift=None,
                 name=""):
        self.layers = list(layers)
        if not self.layers:
            raise ValueError("a heterostructure needs at least one layer")
        names = [layer.name for layer in self.layers]
        if len(set(names)) != len(names):
            raise ValueError(f"layer names must be different: {names}")
        for layer in self.layers:
            if layer.tie is not None:
                if layer.tie["to"] not in names or layer.tie["to"] == layer.name:
                    raise ValueError(f"{layer.name}: superstructure of an unknown layer {layer.tie['to']!r}")
                if self.layer(layer.tie["to"]).tie is not None:
                    raise ValueError(f"{layer.name}: the parent {layer.tie['to']!r} is itself a superstructure")
        if int(order) < 1:
            raise ValueError("order must be >= 1")
        self.order = int(order)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.z = float(z)
        self.work_function = float(work_function)
        self.shifts = None if shifts is None else np.asarray(shifts, dtype=float).reshape(len(self.layers), 2)
        self.drift = None if drift is None else tuple(float(v) for v in drift)
        self.name = name

    # ------------------------------------------------------------------ geometry
    def layer(self, name):
        for layer in self.layers:
            if layer.name == name:
                return layer
        raise KeyError(f"no layer {name!r}; layers: {[l.name for l in self.layers]}")

    def geometry(self, layer):
        """(a, b, angle) of a layer, with superstructures resolved from their parent."""
        layer = self.layer(layer) if isinstance(layer, str) else layer
        if layer.tie is None:
            return layer.a, (layer.b if layer.b is not None else layer.a), layer.angle
        parent = self.layer(layer.tie["to"])
        a = layer.tie["scale"] * parent.a
        return a, a, parent.angle + layer.tie["rotation"]

    def lattices(self):
        """Lattice2D objects of the layers (low-level mylattice API)."""
        out = []
        for layer in self.layers:
            a, b, angle = self.geometry(layer)
            out.append(Lattice2D(lattice_type=layer.lattice_type, a=a, b=b, alpha=angle))
        return out

    def multilattice(self):
        """MultiLattice with the amplitudes A_l (low-level mylattice API)."""
        return MultiLattice(self.lattices(), intensity=[layer.amplitude for layer in self.layers])

    @property
    def kappa(self):
        return decay_constant(self.work_function)

    # ------------------------------------------------------------------ spectrum and image
    def spectrum(self):
        """
        Exact Fourier components of the density (mylattice.spectral.Spectrum), with the vacuum decay of every
        component and, if set, the registry shifts and the scan drift (applied to the wavevectors).
        """
        s, c = exponential_coefficients(self.beta, self.gamma, self.order)
        spectrum = self.multilattice().compute_spectrum(
            order=self.order, self_factors=s, cross_factors=c, vacuum_decay=self.z > 0, z_tip=self.z,
            kappa=self.kappa, frac_shifts=self.shifts, cross_weights="multinomial")
        if self.drift is not None and any(self.drift):
            e1, e2 = self.drift
            M = np.array([[1 + e1, e2], [e2, 1 - e1]])
            spectrum = Spectrum(spectrum.keys, spectrum.q @ M, spectrum.coef, spectrum.coef_bare, spectrum.damping,
                                spectrum.order, spectrum.lattice_mask, spectrum.is_dc, spectrum.half,
                                spectrum.hermitian)
        return spectrum

    def simulate(self, size=100.0, pixels=256, normalize=True, prune_tol=1e-12, single_precision=False):
        """
        Simulated STM image of a square field of view.

        Parameters
        ----------
        size : float
            Width of the image in Angstrom.
        pixels : int
            Pixels per side; the pixel size is size / pixels and the pixel centres are symmetric around 0.
        normalize : bool
            Scale the image to [0, 1] (as a min-max normalized STM image).
        prune_tol : float
            Leave out the Fourier components weaker than prune_tol times the strongest one. The default keeps
            everything; 1e-4 is several times faster and changes the image by less than about 1e-3 (previews).
        single_precision : bool
            Synthesize in single precision (faster, about 1e-6 relative accuracy).

        Returns
        -------
        Simulation
        """
        pixels = int(pixels)
        dx = float(size) / pixels
        coords = (np.arange(pixels) - 0.5 * (pixels - 1)) * dx
        spectrum = self.spectrum()
        image = spectrum.evaluate(coords, coords, prune_tol=prune_tol, single_precision=single_precision,
                                  merge=True)
        if normalize:
            span = image.max() - image.min()
            image = (image - image.min()) / span if span > 0 else np.zeros_like(image)
        return Simulation(self, image, dx, spectrum)

    def harmonics(self, min_amplitude=1e-3, max_q=None):
        """
        Table of the Fourier peaks of the model (HarmonicTable), strongest first, each with its order, the layers
        that produce it and its period. Amplitudes are relative to the strongest peak.
        """
        return HarmonicTable.from_spectrum(self.spectrum(), [l.name for l in self.layers], min_amplitude, max_q)

    def peaks(self, min_amplitude=1e-3, max_q=None, spectrum=None):
        """
        Fast list of the Fourier peaks (one per +-q pair, strongest first), without the text labels of
        `harmonics`: a dict of arrays 'q' (P, 2), 'q_abs', 'amplitude' (relative to the strongest peak),
        'order' (lowest order), 'lattice_mask' (bit l set when layer l takes part in the lowest-order combination,
        the origin of the peak as in `harmonics`), 'coincident_mask' (other layers whose combinations land on the
        same wavevector, e.g. a commensurate superstructure and its parent) and 'kind' ('first order',
        'self harmonic' or 'cross'). Meant for interactive plots, where `harmonics` would be too slow.
        """
        spectrum = self.spectrum() if spectrum is None else spectrum
        table = spectrum.peak_table(min_rel_amplitude=min_amplitude)
        table["coincident_mask"] = table["lattice_mask"] & ~table["origin_mask"]
        table["lattice_mask"] = table.pop("origin_mask")
        if len(table["amplitude"]):
            table["amplitude"] = table["amplitude"] / table["amplitude"].max()
        if max_q is not None:
            keep = table["q_abs"] <= max_q
            table = {k: v[keep] for k, v in table.items()}
        n_layers = np.array([bin(int(m)).count("1") for m in table["lattice_mask"]], dtype=int)
        table["kind"] = np.where(table["order"] == 1, "first order",
                                 np.where(n_layers <= 1, "self harmonic", "cross"))
        return table

    # ------------------------------------------------------------------ description
    def summary(self):
        """Readable description: layers, model parameters, twist angles and moire periods of every pair."""
        lines = [f"Heterostructure {self.name}".rstrip(),
                 f"  model: order N = {self.order}, beta = {self.beta:.4g}, gamma = {self.gamma:.4g}, "
                 f"z = {self.z:.4g} A (vacuum decay {'on' if self.z > 0 else 'off'})"]
        for layer in self.layers:
            a, b, angle = self.geometry(layer)
            extra = f" x {b:.4f}" if layer.lattice_type == "rectangular" else ""
            tie = f" (superstructure of {layer.tie['to']})" if layer.tie else ""
            lines.append(f"  {layer.name:12s} {layer.lattice_type:11s} a = {a:.4f}{extra} A, angle = {angle:8.3f} deg, "
                         f"A = {layer.amplitude:.4g}{tie}")
        pairs = []
        lattices = [l for l in self.layers if l.lattice_type != "stripe" and l.tie is None]
        for i, li in enumerate(lattices):
            for lj in lattices[i + 1:]:
                info = moire(self, li.name, lj.name)
                if info is not None and info["period"] > max(self.geometry(li)[0], self.geometry(lj)[0]):
                    if info["lattice_constant"] is not None:
                        what = (f"moire period (lattice constant) {info['lattice_constant']:.2f} A, FFT peak at the "
                                f"row spacing {info['period']:.2f} A")
                    else:
                        what = f"moire row spacing {info['period']:.2f} A"
                    pairs.append(f"  {lj.name} rotated by {info['twist']:+.3f} deg relative to {li.name}: {what} "
                                 f"(wavevector at {info['angle']:.1f} deg)")
        if pairs:
            lines.append("  moire of the atomic lattices (difference of first-shell wavevectors):")
            lines += pairs
        return "\n".join(lines)

    def __repr__(self):
        return (f"Heterostructure({[l.name for l in self.layers]}, order={self.order}, beta={self.beta:.4g}, "
                f"gamma={self.gamma:.4g}, z={self.z:.4g})")

    def copy(self, **changes):
        """Copy with some parameters changed, e.g. system.copy(z=3.0, order=4)."""
        new = copy.deepcopy(self)
        for key, value in changes.items():
            if not hasattr(new, key):
                raise AttributeError(f"Heterostructure has no parameter {key!r}")
            setattr(new, key, value)
        return new

    # ------------------------------------------------------------------ files
    def to_dict(self):
        out = {"name": self.name, "layers": [layer.to_dict() for layer in self.layers],
               "model": {"order": self.order, "beta": _short(self.beta), "gamma": _short(self.gamma),
                         "z": _short(self.z), "work_function": self.work_function}}
        if self.shifts is not None:
            out["shifts"] = np.round(self.shifts, 6).tolist()
        if self.drift is not None:
            out["drift"] = [round(v, 6) for v in self.drift]
            out["_note"] = ("shifts and drift come from a fit to an image: the drift distorts the image like a scan "
                            "distortion and moves the Fourier peaks; remove both lines to get the undistorted model")
        return out

    @classmethod
    def from_dict(cls, d):
        """Heterostructure from a system-file dictionary (see docs/system_file.md)."""
        if not isinstance(d, dict) or "layers" not in d:
            raise ValueError("a system file needs a `layers:` list (see docs/system_file.md)")
        unknown = sorted(set(d) - set(SYSTEM_KEYS))
        if unknown:
            raise ValueError(f"unknown section(s) {unknown}; allowed: {', '.join(k for k in SYSTEM_KEYS if k[0] != '_')}")
        image = dict(d.get("image") or {})
        if set(image) - {"size", "pixels"}:
            raise ValueError(f"unknown image settings {sorted(set(image) - {'size', 'pixels'})}; allowed: size, pixels")
        model = dict(d.get("model", {}))
        unknown = set(model) - {"order", "beta", "gamma", "z", "work_function"}
        if unknown:
            raise ValueError(f"unknown model parameters {sorted(unknown)}; allowed: order, beta, gamma, z, "
                             f"work_function")
        return cls([Layer.from_dict(entry) for entry in d["layers"]], order=model.get("order", 3),
                   beta=model.get("beta", 1.0), gamma=model.get("gamma", 1.0), z=model.get("z", 0.0),
                   work_function=model.get("work_function", 4.5), shifts=d.get("shifts"), drift=d.get("drift"),
                   name=d.get("name", ""))

    def to_yaml(self, image=None):
        """Text of the YAML system file (optionally with an `image:` section {'size': A, 'pixels': n})."""
        import yaml
        d = self.to_dict()
        if image:
            d["image"] = {k: image[k] for k in ("size", "pixels") if k in image}
        return "# mylattice system file (see docs/system_file.md)\n" + yaml.safe_dump(d, sort_keys=False,
                                                                                     default_flow_style=None)

    def save(self, path, image=None):
        """Write the system file (YAML for .yaml/.yml, JSON otherwise)."""
        path = os.fspath(path)
        with open(path, "w") as f:
            if path.lower().endswith((".yaml", ".yml")):
                f.write(self.to_yaml(image))
            else:
                d = self.to_dict()
                if image:
                    d["image"] = dict(image)
                json.dump(d, f, indent=1)
        return path

    def to_python(self, size=100.0, pixels=256):
        """Text of a stand-alone Python script that rebuilds this system and simulates it (mylattice API)."""
        lines = ["# Generated by mylattice: rebuild this system and simulate its STM image",
                 "from mylattice import Layer, Heterostructure", "", "layers = ["]
        for layer in self.layers:
            if layer.tie is not None:
                args = (f"{layer.tie['to']!r}, scale={_num(layer.tie['scale'])}, rotation={_num(layer.tie['rotation'])}, "
                        f"amplitude={_num(layer.amplitude)}, name={layer.name!r}, lattice_type={layer.lattice_type!r}")
                lines.append(f"    Layer.superstructure({args}),")
            else:
                b = f", b={_num(layer.b)}" if layer.b is not None else ""
                mat = f", material={layer.material!r}" if layer.material else ""
                lines.append(f"    Layer({layer.name!r}, {layer.lattice_type!r}, a={_num(layer.a)}{b}, angle={_num(layer.angle)}, "
                             f"amplitude={_num(layer.amplitude)}{mat}),")
        lines.append("]")
        extra = ""
        if self.shifts is not None:
            extra += f",\n                         shifts={np.round(self.shifts, 6).tolist()!r}"
        if self.drift is not None:
            extra += f",\n                         drift={[round(v, 6) for v in self.drift]!r}"
        lines += [f"system = Heterostructure(layers, order={self.order}, beta={_num(self.beta)}, gamma={_num(self.gamma)}, "
                  f"z={_num(self.z)}, work_function={_num(self.work_function)}, name={self.name!r}{extra})",
                  "print(system.summary())",
                  f"sim = system.simulate(size={float(size)!r}, pixels={int(pixels)})",
                  "sim.plot(path='simulation.png')          # image + FFT with the harmonics circled",
                  "print(sim.harmonics().to_text(20))       # strongest Fourier peaks: order, origin, period", ""]
        return "\n".join(lines)

    @classmethod
    def from_file(cls, path):
        """Read a system file (YAML or JSON). An `image:` section (size, pixels) is kept as `.image_settings`."""
        with open(path) as f:
            text = f.read()
        if path.lower().endswith((".yaml", ".yml")):
            import yaml
            d = yaml.safe_load(text)
        else:
            d = json.loads(text)
        if isinstance(d, dict) and "lattices" in d and "layers" not in d:
            return cls.from_fit(d)
        system = cls.from_dict(d)
        system.image_settings = dict(d.get("image", {}))
        return system

    @classmethod
    def from_fit(cls, fit):
        """
        Heterostructure from the result of the ML inference or refinement (fit.json of `python -m mylattice.ml
        infer/refine`, a dict or a path): geometry, amplitudes, beta, gamma, z, registry and drift.
        """
        if isinstance(fit, (str, os.PathLike)):
            with open(fit) as f:
                fit = json.load(f)
        if fit.get("coefficient_model", "exponential") != "exponential" and "beta" not in fit:
            raise ValueError("this fit uses independent coefficients s_n, c_n; Heterostructure needs the "
                             "exponential law (beta, gamma)")
        layers = []
        for name, entry in fit["lattices"].items():
            layers.append(Layer(name, entry.get("type", "triangular"), a=entry["a"], b=entry.get("b"),
                                angle=entry["angle"], amplitude=entry.get("amplitude", 1.0)))
        order = len(fit.get("s", [])) or int(fit.get("order", 3))
        return cls(layers, order=order, beta=fit.get("beta", 1.0), gamma=fit.get("gamma", 1.0), z=fit.get("z", 0.0),
                   shifts=fit.get("frac"), drift=fit.get("drift"), name=fit.get("name", ""))


def lattice_constant_of_peak(lattice_type, spacing):
    """Lattice constant behind a first-order peak of row spacing `spacing`: 2 d / sqrt(3) for a hexagonal
    (triangular or honeycomb) lattice, d for a square or rectangular lattice (a or b) and for a stripe."""
    return float(spacing) * (2.0 / np.sqrt(3.0) if lattice_type in ("triangular", "honeycomb") else 1.0)


def moire(system, first, second):
    """
    Longest first-order moire between two layers (differences of their first-shell wavevectors).

    Returns {'twist': relative angle reduced to the lattice period (deg), 'period': row spacing 2 pi / |q| of the
    moire wave (A; where its FFT peak is), 'lattice_constant': the moire period in the usual sense, the distance
    between equivalent stackings (A: 2 / sqrt(3) times the row spacing for two hexagonal lattices, the row spacing
    for two square lattices, None otherwise), 'angle' (deg), 'q' (1/A)}, or None if one of the layers is a stripe
    without a partner direction.
    """
    li, lj = system.layer(first), system.layer(second)
    lat = {l.name: lat for l, lat in zip(system.layers, system.lattices())}
    gi = np.array(lat[li.name].first_shell_neighbors, dtype=float).reshape(-1, 2)
    gj = np.array(lat[lj.name].first_shell_neighbors, dtype=float).reshape(-1, 2)
    if len(gi) == 0 or len(gj) == 0:
        return None
    diff = (gi[:, None, :] - gj[None, :, :]).reshape(-1, 2)
    k = np.hypot(diff[:, 0], diff[:, 1])
    ok = k > 1e-9
    if not np.any(ok):
        return {"twist": 0.0, "period": float("inf"), "angle": 0.0, "q": 0.0}
    kmin = np.min(np.where(ok, k, np.inf))
    # the equivalent directions of the shortest difference: report the one with the smallest angle (0-180 deg)
    same = np.where(ok & (k < kmin * (1 + 1e-6)))[0]
    i = same[np.argmin(np.degrees(np.arctan2(diff[same, 1], diff[same, 0])) % 180.0)]
    period = ANGLE_PERIOD.get(li.lattice_type, 60.0)
    if ANGLE_PERIOD.get(lj.lattice_type, 60.0) != period:
        period = 360.0
    twist = (system.geometry(lj)[2] - system.geometry(li)[2] + period / 2) % period - period / 2
    spacing = float(2 * np.pi / k[i])
    types = {li.lattice_type, lj.lattice_type}
    if types <= {"triangular", "honeycomb"}:
        constant = spacing * 2.0 / np.sqrt(3.0)              # hexagonal moire: rows sqrt(3)/2 of its period apart
    elif types == {"square"}:
        constant = spacing
    else:
        constant = None
    return {"twist": float(twist), "period": spacing, "lattice_constant": None if constant is None else float(constant),
            "angle": float(np.degrees(np.arctan2(diff[i, 1], diff[i, 0])) % 180.0), "q": float(k[i])}


class HarmonicTable:
    """
    Fourier peaks of a model, strongest first (one entry per +-q pair).

    Columns (attributes are arrays; `rows` gives dicts):
        kx, ky    wavevector (1/Angstrom, in radians: q = 2 pi / period)
        q         |q|
        period    real-space period 2 pi / |q| (Angstrom): the row spacing of the plane wave (for a first-order
                  peak of a hexagonal lattice sqrt(3)/2 of its lattice constant)
        angle     direction of q (degrees, 0-180)
        order     lowest order that produces the peak (1 = primary lattice, 2 = second order, ...)
        layers    layers of the lowest-order combination that produces the peak (tuple of names)
        kind      'first order', 'self harmonic' (one layer, order >= 2) or 'cross' (several layers: moire)
        label     that integer combination, e.g. 'HOPG(1,0) + NiBr2(-1,0)' = b1(HOPG) - b1(NiBr2)
        amplitude relative to the strongest peak
        coincident other layers whose higher-order combinations fall on the same wavevector (commensurate
                  lattices, e.g. a CDW and its parent lattice)
    """

    COLUMNS = ("kx", "ky", "q", "period", "angle", "order", "layers", "kind", "label", "amplitude")

    def __init__(self, rows):
        self.rows = list(rows)

    @classmethod
    def from_spectrum(cls, spectrum, names, min_amplitude=1e-3, max_q=None, q_tol=1e-6):
        sel = ~spectrum.is_dc & (np.abs(spectrum.coef) > 0)
        keys, q, coef, order = spectrum.keys[sel], spectrum.q[sel].copy(), spectrum.coef[sel].copy(), spectrum.order[sel]
        mask = spectrum.lattice_mask[sel]
        # one member of every +-q pair: the one with its angle in [0, 180) deg (ky > 0, or ky = 0 and kx > 0)
        flip = (q[:, 1] < -q_tol) | ((np.abs(q[:, 1]) <= q_tol) & (q[:, 0] < 0))
        q[flip] *= -1
        coef[flip] = np.conj(coef[flip])
        keys = np.where(flip[:, None], -keys, keys)
        bins = np.rint(q / q_tol).astype(np.int64)
        keep = np.any(bins != 0, axis=1)
        keys, q, coef, order, mask, bins = keys[keep], q[keep], coef[keep], order[keep], mask[keep], bins[keep]
        if len(q) == 0:
            return cls([])
        uniq, inverse = np.unique(bins, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        n = len(uniq)
        merged = (np.bincount(inverse, weights=coef.real, minlength=n)
                  + 1j * np.bincount(inverse, weights=coef.imag, minlength=n))
        amp = np.abs(merged)
        amp = amp / amp.max() if amp.max() > 0 else amp
        rows = []
        L = len(names)
        for g in np.argsort(-amp):
            if amp[g] < min_amplitude:
                break
            members = np.where(inverse == g)[0]
            # representative: lowest order, then the strongest contribution
            best = members[np.lexsort((-np.abs(coef[members]), order[members]))[0]]
            qq = q[best]
            qa = float(np.hypot(*qq))
            if max_q is not None and qa > max_q:
                continue
            m = int(np.bitwise_or.reduce(mask[members]))
            k = keys[best].reshape(L, 2)
            # origin = the lowest-order combination; commensurate lattices can put other combinations on the same
            # wavevector (listed in 'coincident')
            layers = tuple(names[l] for l in range(L) if np.any(k[l] != 0))
            coincident = tuple(names[l] for l in range(L) if m >> l & 1 and names[l] not in layers)
            terms = [f"{names[l]}({k[l, 0]},{k[l, 1]})" for l in range(L) if np.any(k[l] != 0)]
            o = int(order[best])
            kind = "first order" if o == 1 else ("self harmonic" if len(layers) == 1 else "cross")
            rows.append({"kx": float(qq[0]), "ky": float(qq[1]), "q": qa, "period": 2 * np.pi / qa,
                         "angle": float(np.degrees(np.arctan2(qq[1], qq[0])) % 180.0), "order": o,
                         "layers": layers, "kind": kind, "label": " + ".join(terms), "amplitude": float(amp[g]),
                         "coincident": coincident})
        return cls(rows)

    def __len__(self):
        return len(self.rows)

    def __iter__(self):
        return iter(self.rows)

    def __getitem__(self, i):
        if isinstance(i, str):
            return np.array([r[i] for r in self.rows], dtype=object if i in ("layers", "kind", "label") else float)
        if isinstance(i, slice):
            return HarmonicTable(self.rows[i])
        return self.rows[i]

    @property
    def q_vectors(self):
        """(P, 2) array of the wavevectors (angle in [0, 180) deg; the peaks are at +-q)."""
        return np.array([[r["kx"], r["ky"]] for r in self.rows]).reshape(-1, 2)

    def filter(self, order=None, max_order=None, kind=None, layers=None, min_amplitude=None, max_q=None):
        """Subset of the table, e.g. table.filter(kind='cross', max_order=3)."""
        rows = self.rows
        if order is not None:
            rows = [r for r in rows if r["order"] == order]
        if max_order is not None:
            rows = [r for r in rows if r["order"] <= max_order]
        if kind is not None:
            rows = [r for r in rows if r["kind"] == kind]
        if layers is not None:
            want = set([layers] if isinstance(layers, str) else layers)
            rows = [r for r in rows if want <= set(r["layers"])]
        if min_amplitude is not None:
            rows = [r for r in rows if r["amplitude"] >= min_amplitude]
        if max_q is not None:
            rows = [r for r in rows if r["q"] <= max_q]
        return HarmonicTable(rows)

    def to_text(self, n=None):
        """Aligned text table of the first n peaks."""
        head = f"{'#':>3} {'order':>5} {'kind':13} {'|q| (1/A)':>9} {'period (A)':>10} {'angle':>6} {'ampl.':>7}  origin"
        lines = [head, "-" * len(head)]
        for i, r in enumerate(self.rows[:n]):
            lines.append(f"{i + 1:>3} {r['order']:>5} {r['kind']:13} {r['q']:9.4f} {r['period']:10.3f} "
                         f"{r['angle']:6.1f} {r['amplitude']:7.4f}  {r['label']}")
        if n is not None and len(self.rows) > n:
            lines.append(f"... {len(self.rows) - n} more")
        return "\n".join(lines)

    def __str__(self):
        return self.to_text(30)

    def to_csv(self, path):
        """Write the table as CSV (opens in any spreadsheet program)."""
        import csv
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["kx_1/A", "ky_1/A", "q_1/A", "period_A", "angle_deg", "order", "kind", "layers", "label",
                        "relative_amplitude"])
            for r in self.rows:
                w.writerow([f"{r['kx']:.6f}", f"{r['ky']:.6f}", f"{r['q']:.6f}", f"{r['period']:.4f}",
                            f"{r['angle']:.3f}", r["order"], r["kind"], "+".join(r["layers"]), r["label"],
                            f"{r['amplitude']:.6g}"])
        return path


class Simulation:
    """
    Simulated image of a Heterostructure (returned by Heterostructure.simulate).

    Attributes
    ----------
    image : (n, n) array, rows with y increasing upward (plot with origin='lower')
    dx : pixel size (Angstrom); size : width of the image (Angstrom)
    x, y : pixel-centre coordinates (Angstrom)
    system : the Heterostructure
    spectrum : its exact Fourier components (mylattice.spectral.Spectrum)
    """

    def __init__(self, system, image, dx, spectrum):
        self.system = system
        self.image = image
        self.dx = float(dx)
        self.spectrum = spectrum
        n = image.shape[0]
        self.x = (np.arange(n) - 0.5 * (n - 1)) * self.dx
        self.y = self.x.copy()

    @property
    def size(self):
        return self.image.shape[1] * self.dx

    @property
    def extent(self):
        h = 0.5 * self.size
        return (-h, h, -h, h)

    @property
    def nyquist(self):
        """Largest wavevector resolved by the pixel size (pi / dx, 1/Angstrom)."""
        return np.pi / self.dx

    def fft(self, window=True, pad=2):
        """Logarithm of the Fourier power of the image: (log_power, kx, ky), k in 1/Angstrom (radians)."""
        from .analysis import fourier_power
        return fourier_power(self.image, self.dx, window=window, pad=pad)

    def harmonics(self, min_amplitude=1e-3):
        """Fourier peaks of the model inside the resolved range (|kx|, |ky| < Nyquist)."""
        table = HarmonicTable.from_spectrum(self.spectrum, [l.name for l in self.system.layers], min_amplitude)
        return HarmonicTable([r for r in table if abs(r["kx"]) < self.nyquist and abs(r["ky"]) < self.nyquist])

    def plot(self, kmax=None, min_amplitude=0.01, max_order=None, title=None, path=None):
        """
        Figure with the image and its Fourier power, the harmonics of the model circled and coloured by order.

        kmax : largest |k| shown (1/Angstrom; default: the Nyquist frequency); min_amplitude : smallest relative
        amplitude of the circled harmonics; path : save the figure there (png, pdf, svg).
        """
        from .plotting import plot_simulation
        return plot_simulation(self, kmax=kmax, min_amplitude=min_amplitude, max_order=max_order, title=title,
                               path=path)

    def save(self, folder, prefix="simulation", min_amplitude=1e-3, figure=True):
        """
        Write the results to a folder:
            <prefix>.png                 figure (image, FFT, circled harmonics)
            <prefix>_image.txt / .npy    image as a matrix (top row first in the .txt, as in an image file)
            <prefix>_harmonics.csv       table of the Fourier peaks (order, origin, period, amplitude)
            <prefix>_system.yaml         the parameters (can be read back with Heterostructure.from_file)
        """
        os.makedirs(folder, exist_ok=True)
        base = os.path.join(folder, prefix)
        np.save(base + "_image.npy", self.image)
        np.savetxt(base + "_image.txt", self.image[::-1], fmt="%.6g",
                   header=f"Channel: mylattice simulation (top row first)\nWidth: {self.size / 10:.6g} nm\n"
                          f"Height: {self.image.shape[0] * self.dx / 10:.6g} nm")
        self.harmonics(min_amplitude).to_csv(base + "_harmonics.csv")
        self.system.save(base + "_system.yaml")
        if figure:
            self.plot(path=base + ".png")
        return folder
