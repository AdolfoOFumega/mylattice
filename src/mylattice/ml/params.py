"""Parameter space of a targeted inference: priors, sampling, target codec, derived quantities.

Physical parameters of a batch (all float64 tensors):
    a, b, alpha, A : (B, L)   lattice constants (b = a except rectangular), alpha in degrees, amplitudes
    s, c           : (B, N)   self/cross factors of orders 1..N (s[:, 0] = 1, c[:, 0] = 0: gauge)
    beta, gamma    : (B,)     exponential coefficient law only (system.coefficient_model == 'exponential'):
                              s_n = beta^(n-1)/n!, c_n = gamma beta^(n-1)/n! (cross products also weighted by the
                              multinomial n!/prod m_l! in the spectrum); s and c are then derived
    z, blur        : (B,)     vacuum-decay distance and spectral Gaussian blur (Angstrom)
    frac           : (B, L, 2) translations (fractional coordinates; nuisance)
    drift          : (B, 2)   traceless-symmetric strain (e1, e2) of the scan: r_sample = M r_image

Network targets:
    scalars  z-scored log (log-uniform priors) or linear values of the free scalar parameters
    angles   psi = 2 pi theta / period of: the global angle of the reference lattice, the angle of
             every other lattice relative to it (period gcd(p_l, p_ref)) and, when p_l > gcd, the
             global angle of that lattice (period p_l) to select the branch
    aux      drift (e1, e2) scaled by its prior bound
"""
import itertools
import math

import numpy as np
import torch

from .config import ANGLE_PERIODS
from ..spectral import reciprocal_indices
from .geometry import lattice_reciprocal


def _gcd_period(p1, p2):
    return float(math.gcd(int(round(p1)), int(round(p2))))


def apply_ties(params, ties):
    """
    Commensurate superstructures: a = scale * a_parent, b = scale * b_parent and
    alpha = alpha_parent + angle for every tied lattice (functional, autograd safe).
    """
    if not ties:
        return params
    params = dict(params)
    columns = {key: list(params[key].unbind(dim=1)) for key in ("a", "b", "alpha")}
    for l, parent, scale, angle in ties:
        columns["a"][l] = scale * columns["a"][parent]
        columns["b"][l] = scale * columns["b"][parent]
        columns["alpha"][l] = columns["alpha"][parent] + angle
    for key, cols in columns.items():
        params[key] = torch.stack(cols, dim=1)
    return params


def exponential_factors(beta, gamma, N):
    """Self and cross factors (B, N) of the exponential law from beta, gamma (B,) (autograd safe)."""
    cols_s = [torch.ones_like(beta)]
    cols_c = [torch.zeros_like(beta)]
    for n in range(2, N + 1):
        f = beta ** (n - 1) / math.factorial(n)
        cols_s.append(f)
        cols_c.append(gamma * f)
    return torch.stack(cols_s, dim=1), torch.stack(cols_c, dim=1)


class ParameterSpace:
    """Priors and target encoding of one SystemSpec (see module docstring)."""

    def __init__(self, system, drift_max=0.0):
        self.system = system
        self.drift_max = float(drift_max)
        self.L = len(system.lattices)
        self.N = system.order
        ref = system.reference_index
        self.ref = ref

        # free scalar parameters: (name, prior, kind, index)
        self.scalars = []
        for l, lattice in enumerate(system.lattices):
            if not lattice.a.is_fixed:
                self.scalars.append((f"a.{lattice.name}", lattice.a, "a", l))
            if lattice.b is not None and not lattice.b.is_fixed:
                self.scalars.append((f"b.{lattice.name}", lattice.b, "b", l))
            if l != ref and not lattice.amplitude.is_fixed:
                self.scalars.append((f"A.{lattice.name}", lattice.amplitude, "A", l))
        self.exponential = system.coefficient_model == "exponential"
        if self.exponential:
            for name, prior in (("beta", system.beta), ("gamma", system.gamma)):
                if not prior.is_fixed:
                    self.scalars.append((name, prior, name, 0))
        else:
            for n in range(2, self.N + 1):
                if not system.s[n].is_fixed:
                    self.scalars.append((f"s{n}", system.s[n], "s", n))
                if not system.c[n].is_fixed:
                    self.scalars.append((f"c{n}", system.c[n], "c", n))
        if not system.z.is_fixed:
            self.scalars.append(("z", system.z, "z", 0))
        if not system.blur.is_fixed:
            self.scalars.append(("blur", system.blur, "blur", 0))

        # angle targets: (name, period, kind, lattice index)
        reference = system.lattices[ref]
        self.angles = []
        if not reference.angle.is_fixed:
            self.angles.append((f"theta.{reference.name}", reference.period, "global", ref))
        for l, lattice in enumerate(system.lattices):
            if l == ref or lattice.angle.is_fixed:
                continue
            g = _gcd_period(lattice.period, reference.period)
            self.angles.append((f"dtheta.{lattice.name}", g, "relative", l))
            if lattice.period > g:
                self.angles.append((f"theta.{lattice.name}", lattice.period, "branch", l))

        self.ties = system.tied()
        self.aux = ["drift.e1", "drift.e2"] if self.drift_max > 0 else []
        self.first_indices = [reciprocal_indices(lat.template()) for lat in system.lattices]
        moments = [prior.transformed_moments() for _, prior, _, _ in self.scalars]
        self.scalar_mean = torch.tensor([m for m, _ in moments], dtype=torch.float64)
        self.scalar_std = torch.tensor([s for _, s in moments], dtype=torch.float64)

    # --- sizes and names ---

    @property
    def n_scalar(self):
        return len(self.scalars)

    @property
    def n_angle(self):
        return len(self.angles)

    @property
    def n_aux(self):
        return len(self.aux)

    @property
    def scalar_names(self):
        return [name for name, _, _, _ in self.scalars]

    @property
    def angle_names(self):
        return [name for name, _, _, _ in self.angles]

    # --- sampling ---

    def _sample_prior(self, prior, n, gen):
        u = torch.rand(n, generator=gen, dtype=torch.float64, device=gen.device)
        if prior.is_fixed:
            return torch.full((n,), prior.value, dtype=torch.float64, device=gen.device)
        if prior.is_log:
            return torch.exp(math.log(prior.low) + u * (math.log(prior.high) - math.log(prior.low)))
        return prior.low + u * (prior.high - prior.low)

    def sample(self, n, gen):
        """Draw n parameter sets from the priors (tensors on the device of the generator)."""
        system = self.system
        L, N, dev = self.L, self.N, gen.device
        a = torch.stack([self._sample_prior(lat.a, n, gen) for lat in system.lattices], dim=1)
        b = torch.stack([self._sample_prior(lat.b, n, gen) if lat.b is not None else a[:, l]
                         for l, lat in enumerate(system.lattices)], dim=1)
        A = torch.stack([self._sample_prior(lat.amplitude, n, gen) for lat in system.lattices], dim=1)
        alpha_ref = self._sample_prior(system.lattices[self.ref].angle, n, gen)
        alpha = torch.stack([alpha_ref if l == self.ref else alpha_ref + self._sample_prior(lat.angle, n, gen)
                             for l, lat in enumerate(system.lattices)], dim=1)
        extra = {}
        if self.exponential:
            beta = self._sample_prior(system.beta, n, gen)
            gamma = self._sample_prior(system.gamma, n, gen)
            s, c = exponential_factors(beta, gamma, N)
            extra = {"beta": beta, "gamma": gamma}
        else:
            s = torch.ones(n, N, dtype=torch.float64, device=dev)
            c = torch.zeros(n, N, dtype=torch.float64, device=dev)
            for k in range(2, N + 1):
                s[:, k - 1] = self._sample_prior(system.s[k], n, gen)
                c[:, k - 1] = self._sample_prior(system.c[k], n, gen)
        params = {"a": a, "b": b, "alpha": alpha, "A": A, "s": s, "c": c, **extra,
                  "z": self._sample_prior(system.z, n, gen),
                  "blur": self._sample_prior(system.blur, n, gen),
                  "frac": torch.rand(n, L, 2, generator=gen, dtype=torch.float64, device=dev)}
        if self.drift_max > 0:
            r = self.drift_max * torch.sqrt(torch.rand(n, generator=gen, dtype=torch.float64, device=dev))
            phi = 2 * math.pi * torch.rand(n, generator=gen, dtype=torch.float64, device=dev)
            params["drift"] = torch.stack([r * torch.cos(phi), r * torch.sin(phi)], dim=1)
        else:
            params["drift"] = torch.zeros(n, 2, dtype=torch.float64, device=dev)
        return self.canonicalize(apply_ties(params, self.ties))

    def canonicalize(self, params):
        """Rectangular lattices: a <= b (swap and rotate by 90 degrees otherwise)."""
        params = dict(params)
        for l, lattice in enumerate(self.system.lattices):
            if lattice.lattice_type != "rectangular":
                continue
            swap = params["a"][:, l] > params["b"][:, l]
            if torch.any(swap):
                a, b, alpha = params["a"].clone(), params["b"].clone(), params["alpha"].clone()
                a[swap, l], b[swap, l] = params["b"][swap, l], params["a"][swap, l]
                alpha[swap, l] = alpha[swap, l] + 90.0
                params.update(a=a, b=b, alpha=alpha)
        return params

    # --- forward model inputs ---

    @staticmethod
    def warp_matrix(drift):
        """M = [[1 + e1, e2], [e2, 1 - e1]] (B, 2, 2)."""
        e1, e2 = drift[:, 0], drift[:, 1]
        one = torch.ones_like(e1)
        return torch.stack([torch.stack([one + e1, e2], dim=-1), torch.stack([e2, one - e1], dim=-1)], dim=-2)

    def to_forward(self, params, spectrum):
        """Inputs of TorchSpectrum.forward from physical parameters."""
        recip = spectrum.reciprocal(params["a"], params["b"], params["alpha"])
        out = {"recip": recip, "amps": params["A"], "s": params["s"], "c": params["c"], "frac": params["frac"],
               "z": params["z"], "warp": self.warp_matrix(params["drift"])}
        if bool(torch.any(params["blur"] != 0)):
            out["sigma"] = params["blur"]
        return out

    # --- targets ---

    def _scalar_values(self, params):
        cols = []
        for _, prior, kind, index in self.scalars:
            if kind in ("a", "b", "A"):
                value = params[kind][:, index]
            elif kind in ("s", "c"):
                value = params[kind][:, index - 1]
            else:
                value = params[kind]
            cols.append(torch.log(value) if prior.is_log else value)
        if not cols:
            return torch.zeros(params["a"].shape[0], 0, dtype=torch.float64, device=params["a"].device)
        return torch.stack(cols, dim=1)

    def _angle_values(self, params):
        """Target angles in degrees, each wrapped to [0, period)."""
        alpha = params["alpha"]
        cols = []
        for _, period, kind, l in self.angles:
            if kind == "relative":
                theta = alpha[:, l] - alpha[:, self.ref]
            else:
                theta = alpha[:, l]
            cols.append(torch.remainder(theta, period))
        if not cols:
            return torch.zeros(alpha.shape[0], 0, dtype=torch.float64, device=alpha.device)
        return torch.stack(cols, dim=1)

    def angle_periods(self, device=None):
        return torch.tensor([p for _, p, _, _ in self.angles], dtype=torch.float64, device=device)

    def encode(self, params):
        """Network targets: z-scored scalars (B, S), angles psi in [0, 2 pi) (B, A), aux (B, X)."""
        dev = params["a"].device
        scalar = (self._scalar_values(params) - self.scalar_mean.to(dev)) / self.scalar_std.to(dev)
        psi = 2 * math.pi * self._angle_values(params) / self.angle_periods(dev)
        aux = params["drift"] / self.drift_max if self.drift_max > 0 else params["drift"][:, :0]
        return {"scalar": scalar, "angle": psi, "aux": aux}

    # --- decoding network outputs ---

    def decode(self, mu, logvar, angle_vec, angle_kappa, aux_mu=None):
        """
        Physical point estimates and uncertainties from network outputs.

        Returns a dict with 'params' (physical parameter batch at the predicted means,
        translations zero), 'scalar' {name: (value, std_transformed, low68, high68)} arrays,
        'angle' {name: (degrees, std_degrees)}, 'aux' {name: value}.
        """
        mu = mu.detach().to(torch.float64).cpu()
        logvar = logvar.detach().to(torch.float64).cpu()
        mean, std = self.scalar_mean, self.scalar_std
        t_mu = mu * std + mean
        t_sd = torch.exp(0.5 * logvar) * std
        scalars = {}
        for j, (name, prior, _, _) in enumerate(self.scalars):
            if prior.is_log:
                value = torch.exp(t_mu[:, j])
                low, high = torch.exp(t_mu[:, j] - t_sd[:, j]), torch.exp(t_mu[:, j] + t_sd[:, j])
            else:
                value = t_mu[:, j]
                low, high = value - t_sd[:, j], value + t_sd[:, j]
            scalars[name] = (value, t_sd[:, j], low, high)

        vec = angle_vec.detach().to(torch.float64).cpu()
        kappa = angle_kappa.detach().to(torch.float64).cpu()
        angles = {}
        periods = self.angle_periods()
        for j, (name, period, _, _) in enumerate(self.angles):
            psi = torch.atan2(vec[:, j, 1], vec[:, j, 0])
            degrees = torch.remainder(psi * period / (2 * math.pi), period)
            angles[name] = (degrees, periods[j] / (2 * math.pi) / torch.sqrt(kappa[:, j].clamp_min(1e-6)))

        aux = {}
        if aux_mu is not None and self.n_aux:
            values = aux_mu.detach().to(torch.float64).cpu() * self.drift_max
            aux = {name: values[:, j] for j, name in enumerate(self.aux)}
        return {"params": self.assemble(scalars, angles, aux), "scalar": scalars, "angle": angles, "aux": aux}

    def assemble(self, scalars, angles, aux=None):
        """Physical parameter batch from decoded scalar values and angles (degrees)."""
        system = self.system
        n = None
        for value in list(scalars.values()) + list(angles.values()):
            n = value[0].shape[0]
            break
        n = n or 1
        L, N = self.L, self.N

        def get_scalar(name, prior):
            if name in scalars:
                return scalars[name][0]
            return torch.full((n,), prior.value if prior.is_fixed else prior.center(), dtype=torch.float64)

        a = torch.stack([get_scalar(f"a.{lat.name}", lat.a) for lat in system.lattices], dim=1)
        b = torch.stack([get_scalar(f"b.{lat.name}", lat.b) if lat.b is not None else a[:, l]
                         for l, lat in enumerate(system.lattices)], dim=1)
        A = torch.stack([get_scalar(f"A.{lat.name}", lat.amplitude) for lat in system.lattices], dim=1)
        extra = {}
        if self.exponential:
            beta, gamma = get_scalar("beta", system.beta), get_scalar("gamma", system.gamma)
            s, c = exponential_factors(beta, gamma, N)
            extra = {"beta": beta, "gamma": gamma}
        else:
            s = torch.ones(n, N, dtype=torch.float64)
            c = torch.zeros(n, N, dtype=torch.float64)
            for k in range(2, N + 1):
                s[:, k - 1] = get_scalar(f"s{k}", system.s[k])
                c[:, k - 1] = get_scalar(f"c{k}", system.c[k])

        reference = system.lattices[self.ref]
        alpha_ref = angles[f"theta.{reference.name}"][0] if f"theta.{reference.name}" in angles else \
            torch.full((n,), reference.angle.center(), dtype=torch.float64)
        alpha = torch.zeros(n, L, dtype=torch.float64)
        alpha[:, self.ref] = alpha_ref
        for l, lattice in enumerate(system.lattices):
            if l == self.ref:
                continue
            if f"dtheta.{lattice.name}" not in angles:
                alpha[:, l] = alpha_ref + lattice.angle.center()
                continue
            g = _gcd_period(lattice.period, reference.period)
            delta = angles[f"dtheta.{lattice.name}"][0]
            # representative of the relative angle closest to the centre of its prior
            centre = lattice.angle.center()
            delta = delta + g * torch.round((centre - delta) / g)
            theta = alpha_ref + delta
            if f"theta.{lattice.name}" in angles:
                # branch: alpha_ref + delta + k g closest (mod period) to the predicted global angle
                branch = angles[f"theta.{lattice.name}"][0]
                k_max = int(round(lattice.period / g))
                options = torch.stack([theta + k * g for k in range(k_max)], dim=1)
                diff = torch.remainder(options - branch[:, None] + 0.5 * lattice.period, lattice.period) \
                    - 0.5 * lattice.period
                theta = options[torch.arange(n), diff.abs().argmin(dim=1)]
            alpha[:, l] = theta

        drift = torch.zeros(n, 2, dtype=torch.float64)
        if aux:
            drift = torch.stack([aux.get("drift.e1", drift[:, 0]), aux.get("drift.e2", drift[:, 1])], dim=1)
        return apply_ties({"a": a, "b": b, "alpha": alpha, "A": A, "s": s, "c": c, **extra,
                           "z": get_scalar("z", system.z), "blur": get_scalar("blur", system.blur),
                           "frac": torch.zeros(n, L, 2, dtype=torch.float64), "drift": drift}, self.ties)

    # --- reference parameter sets ---

    def from_dict(self, fit):
        """Physical parameter batch (n = 1) from a dict such as the config's reference_fit."""
        system = self.system
        lattices = {name: dict(entry) for name, entry in fit["lattices"].items()}
        for lat in system.lattices:
            entry = lattices.setdefault(lat.name, {})
            entry.setdefault("a", 1.0)                       # tied lattices: set from the parent below
            entry.setdefault("angle", 0.0)
        a = torch.tensor([[lattices[lat.name]["a"] for lat in system.lattices]], dtype=torch.float64)
        b = torch.tensor([[lattices[lat.name].get("b", lattices[lat.name]["a"]) for lat in system.lattices]],
                         dtype=torch.float64)
        alpha = torch.tensor([[lattices[lat.name]["angle"] for lat in system.lattices]], dtype=torch.float64)
        A = torch.tensor([[lattices[lat.name].get("amplitude", 1.0) for lat in system.lattices]], dtype=torch.float64)
        extra = {}
        if self.exponential:
            # beta, gamma of an exponential-law fit; otherwise the centre of the priors
            beta = torch.tensor([float(fit.get("beta", system.beta.value if system.beta.is_fixed
                                                else system.beta.center()))], dtype=torch.float64)
            gamma = torch.tensor([float(fit.get("gamma", system.gamma.value if system.gamma.is_fixed
                                                  else system.gamma.center()))], dtype=torch.float64)
            s, c = exponential_factors(beta, gamma, self.N)
            extra = {"beta": beta, "gamma": gamma}
        else:
            s = torch.ones(1, self.N, dtype=torch.float64)
            c = torch.zeros(1, self.N, dtype=torch.float64)
            for k in range(2, self.N + 1):
                # orders missing from the dict (e.g. an order-3 fit used for an order-4 model): centre of the prior
                s[0, k - 1] = fit["s"][k - 1] if k - 1 < len(fit["s"]) else system.s[k].center()
                c[0, k - 1] = fit["c"][k - 1] if k - 1 < len(fit["c"]) else system.c[k].center()
        frac = np.zeros((self.L, 2))
        given = np.asarray(fit.get("frac", []), dtype=float).reshape(-1, 2)
        frac[:min(len(given), self.L)] = given[:self.L]           # lattices missing from the dict: no translation
        frac = torch.tensor(frac, dtype=torch.float64).reshape(1, self.L, 2)
        drift = torch.tensor([fit.get("drift", [0.0, 0.0])], dtype=torch.float64)
        params = {"a": a, "b": b, "alpha": alpha, "A": A, "s": s, "c": c, **extra,
                  "z": torch.tensor([float(fit.get("z", 0.0))], dtype=torch.float64),
                  "blur": torch.tensor([float(fit.get("blur_sigma", 0.0))], dtype=torch.float64),
                  "frac": frac, "drift": drift}
        return self.canonicalize(apply_ties(params, self.ties))

    def to_dict(self, params, i=0):
        """Plain dict (JSON/YAML friendly) of parameter set i of a batch."""
        system = self.system
        params = {k: v.detach().cpu() for k, v in params.items()}
        out = {"lattices": {}}
        for l, lat in enumerate(system.lattices):
            entry = {"type": lat.lattice_type, "a": float(params["a"][i, l]), "angle": float(params["alpha"][i, l]),
                     "amplitude": float(params["A"][i, l])}
            if lat.lattice_type == "rectangular":
                entry["b"] = float(params["b"][i, l])
            out["lattices"][lat.name] = entry
        out["s"] = [float(v) for v in params["s"][i]]
        out["c"] = [float(v) for v in params["c"][i]]
        if self.exponential:
            # s, c above are derived; the cross products of order n carry the multinomial weights n!/prod m_l!
            out["coefficient_model"] = "exponential"
            out["cross_weights"] = "multinomial"
            out["beta"] = float(params["beta"][i])
            out["gamma"] = float(params["gamma"][i])
        out["z"] = float(params["z"][i])
        out["blur_sigma"] = float(params["blur"][i])
        out["frac"] = params["frac"][i].tolist()
        out["drift"] = [float(v) for v in params["drift"][i]]
        return out

    def check_prior(self, params, margin=0.05):
        """Names of the free parameters of set 0 outside the priors (or within `margin` of an edge)."""
        values = self._scalar_values(params)[0]
        problems = []
        for j, (name, prior, _, _) in enumerate(self.scalars):
            value = float(torch.exp(values[j])) if prior.is_log else float(values[j])
            if not prior.contains(value, margin=margin):
                problems.append(f"{name} = {value:.4g} vs prior {prior.to_dict()}")
        for l, lat in enumerate(self.system.lattices):
            if l == self.ref or lat.angle.is_fixed:
                continue
            delta = float(params["alpha"][0, l] - params["alpha"][0, self.ref])
            low, high = lat.angle.bounds()
            span = high - low
            shifted = low + (delta - low) % lat.period if span < lat.period else None
            if shifted is not None and not (low <= shifted <= high):
                problems.append(f"dtheta.{lat.name} = {delta:.3f} outside {lat.angle.to_dict()}")
        return problems

    def prior_violation(self, params, i=0):
        """How far parameter set i lies outside the priors: sum over the free scalars of the distance
        outside [low, high] in units of the prior width (log units for log-uniform priors); 0 inside."""
        values = self._scalar_values({k: v.detach() for k, v in params.items()})[i]
        total = 0.0
        for j, (name, prior, _, _) in enumerate(self.scalars):
            low, high = prior.bounds()
            if prior.is_log:
                low, high = math.log(low), math.log(high)
            v = float(values[j])
            total += max(0.0, low - v, v - high) / (high - low)
        return total

    def lattice_offcentre(self, params, i=0):
        """Mean distance of the free lattice constants of parameter set i from the centres of their priors
        (the database values), in units of the prior width (log units for log-uniform priors)."""
        values = self._scalar_values({k: v.detach() for k, v in params.items()})[i]
        dist = []
        for j, (name, prior, kind, _) in enumerate(self.scalars):
            if kind not in ("a", "b"):
                continue
            low, high = prior.bounds()
            if prior.is_log:
                low, high = math.log(low), math.log(high)
            dist.append(abs(float(values[j]) - 0.5 * (low + high)) / (high - low))
        return float(np.mean(dist)) if dist else 0.0

    def partner_sums(self, params, max_waves=None):
        """
        Sums u of 1..max_waves first-shell vectors of the reference lattice and of the superstructures
        tied to it (default max_waves = order - 1): (U (M, 2) tensor, labels). These are the partners
        through which an otherwise invisible lattice shows up in harmonics q = G_l - u of order <= order.
        """
        system = self.system
        ref = self.ref
        max_waves = self.N - 1 if max_waves is None else max_waves
        p = {k: v.detach() for k, v in params.items()}
        waves, names = [], []
        for l, lat in enumerate(system.lattices):
            if l != ref and not any(t[0] == l and t[1] == ref for t in self.ties):
                continue
            G = _first_shell(lat.lattice_type, p["a"][:1, l], p["b"][:1, l], p["alpha"][:1, l],
                             self.first_indices[l])[0]
            waves += list(G)
            names += [lat.name] * G.shape[0]
        sums = {}
        for m in range(1, max(1, max_waves) + 1):
            for combo in itertools.combinations_with_replacement(range(len(waves)), m):
                u = sum(waves[i] for i in combo)
                if float(u.norm()) < 1e-9:
                    continue
                key = (round(float(u[0]), 6), round(float(u[1]), 6))
                if key not in sums:
                    counts = {}
                    for i in combo:
                        counts[names[i]] = counts.get(names[i], 0) + 1
                    sums[key] = (u, "+".join(f"{c}{n}" if c > 1 else n for n, c in counts.items()))
        U = torch.stack([u for u, _ in sums.values()])
        return U, [label for _, label in sums.values()]

    def moire_twins(self, params, max_twins=8, max_waves=None):
        """
        Alternative solutions with the same visible moire harmonics.

        When the Bragg peaks of a lattice l are (nearly) invisible, it is seen only through harmonics
        h = G_l - u, u a sum of up to order - 1 first-shell vectors of the reference and of the
        superstructures tied to it (first order: the moire G_l - G_ref; with a CDW, e.g. G_l - G_ref - q_CDW).
        The shortest such h (the long-wavelength, least damped harmonic) is kept and paired with every other
        partner sum u' of the same composition (same number of waves of each partner lattice): G_l' = h + u'
        explains the same harmonic at the same order with a different lattice constant and angle (for u, u'
        single reference vectors: the partner rotated by 60 m). Returned for every untied
        hexagonal or square lattice l, at most max_twins per lattice, the most plausible under the
        priors first (prior violation, then distance of the lattice constants from the prior centres):
        [(label, params)].
        """
        system = self.system
        out = []
        p = {k: v.detach().clone() for k, v in params.items()}
        U, labels = self.partner_sums(p, max_waves)
        for l, lat in enumerate(system.lattices):
            if l == self.ref or lat.tie is not None or lat.lattice_type not in (
                    "triangular", "honeycomb", "honeycomb_r", "honeycomb_r2", "square"):
                continue
            G_l = _first_shell(lat.lattice_type, p["a"][:1, l], p["b"][:1, l], p["alpha"][:1, l],
                               self.first_indices[l])[0]
            diff = G_l[:, None, :] - U[None, :, :]
            k, j = divmod(int(torch.argmin(diff.norm(dim=-1))), U.shape[0])
            h = diff[k, j]
            unit = _first_shell(lat.lattice_type, torch.ones(1, dtype=torch.float64),
                                torch.ones(1, dtype=torch.float64), torch.zeros(1, dtype=torch.float64),
                                self.first_indices[l])[0]
            g1 = float(unit[0].norm())
            period = lat.period
            phi0 = float(torch.remainder(torch.rad2deg(torch.atan2(unit[:, 1], unit[:, 0])), period).min())
            seen = {(round(float(p["a"][0, l]), 4), round(float(p["alpha"][0, l]) % period, 2))}
            found = []
            for jp in range(U.shape[0]):
                if labels[jp] != labels[j]:
                    # a partner sum of another composition would move h to another order, whose weight the
                    # coefficients can absorb: such alternatives are not resolved by the image either, but are
                    # not moire twins in the sense used here (same harmonic, same order)
                    continue
                Gp = h + U[jp]
                a_new = g1 / float(Gp.norm())
                if not 0.5 < a_new / float(p["a"][0, l]) < 2.0:
                    continue
                alpha_new = math.degrees(math.atan2(float(Gp[1]), float(Gp[0]))) - phi0
                alpha_new += period * round((float(p["alpha"][0, l]) - alpha_new) / period)
                key = (round(a_new, 4), round(alpha_new % period, 2))
                if key in seen:
                    continue
                seen.add(key)
                cand = {k2: v.clone() for k2, v in p.items()}
                cand["a"][0, l] = a_new
                cand["b"][0, l] = a_new
                cand["alpha"][0, l] = alpha_new
                cand = apply_ties(cand, self.ties)
                twist = (alpha_new - float(p["alpha"][0, self.ref]) + period / 2) % period - period / 2
                label = (f"moire twin of {lat.name} (a {a_new:.3f}, twist {twist:.2f} deg; "
                         f"harmonic {lat.name}-{labels[j]} = {lat.name}'-{labels[jp]})")
                found.append((self.prior_violation(cand), self.lattice_offcentre(cand), label, cand))
            found.sort(key=lambda f: (f[0], f[1]))
            out += [(label, cand) for _, _, label, cand in found[:max_twins]]
        return out

    # --- derived quantities ---

    def derived(self, params, spectrum_structure=None):
        """
        Physically meaningful combinations of a parameter batch (dict of (B,) tensors).

        twist.<l>        alpha_l - alpha_ref wrapped to [-g/2, g/2) degrees
        ratio.<l>        a_l / a_ref
        moire.<i>-<j>    row spacing 2 pi / |G_i - G_j| (Angstrom) of the shortest first-shell difference
                         of two atomic (non-stripe) lattices (where its FFT peak is), and its angle (degrees)
        moire_a.<i>-<j>  the moire period in the usual sense (distance between equivalent stackings):
                         2 / sqrt(3) times the row spacing for two hexagonal lattices, equal to it for squares
        a_cal.<l>        lattice constants rescaled so that the calibration lattice has its nominal a
        c2_minus_2s2     combination robust to a weak quadratic display nonlinearity
        """
        system = self.system
        out = {}
        a, alpha = params["a"], params["alpha"]
        reference = system.lattices[self.ref]
        for l, lat in enumerate(system.lattices):
            if l == self.ref:
                continue
            # relative angle modulo the period of the pair (hex-hex: 60); lattices with a longer
            # period (stripe, rectangular) keep their own period so that the branch is visible
            g = max(_gcd_period(lat.period, reference.period), lat.period)
            twist = torch.remainder(alpha[:, l] - alpha[:, self.ref] + 0.5 * g, g) - 0.5 * g
            out[f"twist.{lat.name}"] = twist
            out[f"ratio.{lat.name}"] = a[:, l] / a[:, self.ref]
        atomic = [l for l, lat in enumerate(system.lattices) if lat.lattice_type != "stripe" and lat.tie is None]
        first = {l: _first_shell(lat.lattice_type, a[:, l], params["b"][:, l], alpha[:, l], self.first_indices[l])
                 for l, lat in enumerate(system.lattices) if l in atomic}
        for i in atomic:
            for j in atomic:
                if j <= i:
                    continue
                diff = first[i][:, :, None, :] - first[j][:, None, :, :]
                norm = torch.sqrt((diff ** 2).sum(-1)).flatten(1)
                k = norm.argmin(dim=1)
                q = diff.flatten(1, 2)[torch.arange(len(k)), k]
                name = f"{system.lattices[i].name}-{system.lattices[j].name}"
                out[f"moire.{name}"] = 2 * math.pi / norm.min(dim=1).values
                out[f"moire_angle.{name}"] = torch.remainder(torch.rad2deg(torch.atan2(q[:, 1], q[:, 0])), 60.0)
                types = {system.lattices[i].lattice_type, system.lattices[j].lattice_type}
                if types <= {"triangular", "honeycomb"}:
                    out[f"moire_a.{name}"] = out[f"moire.{name}"] * (2.0 / math.sqrt(3.0))
                elif types == {"square"}:
                    out[f"moire_a.{name}"] = out[f"moire.{name}"]
        if system.calibration:
            cal = system.names.index(system.calibration["lattice"])
            factor = float(system.calibration["a"]) / a[:, cal]
            for l, lat in enumerate(system.lattices):
                out[f"a_cal.{lat.name}"] = a[:, l] * factor
        if self.N >= 2:
            # coefficient of the cross product phi_1 phi_2: c_2 (Eq. 7), 2 c_2 with multinomial weights
            out["c2_minus_2s2"] = (2.0 if self.exponential else 1.0) * params["c"][:, 1] - 2 * params["s"][:, 1]
        return out


def _first_shell(lattice_type, a, b, alpha, indices):
    """First-shell reciprocal vectors (B, M, 2) of a batch of lattices; indices (M, 2) integers."""
    recip = lattice_reciprocal(lattice_type, a, b if lattice_type == "rectangular" else None, alpha)
    n = torch.as_tensor(np.asarray(indices), dtype=recip.dtype, device=recip.device)
    return torch.einsum("mj,bjd->bmd", n, recip)
