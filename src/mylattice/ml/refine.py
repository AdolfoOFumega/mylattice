"""Differentiable refinement of the model parameters against an experimental image.

Losses (on the training grid, after the shared preprocessing):

* FFT loss: |F_exp|^2 ~ g^2 |F_sim|^2 + B(k)^2 on the half plane 0.1 < |k| < kmax, compared in
  log after a Gaussian smoothing in k of s pixels (coarse to fine). B(k) is a smooth background
  estimated once from the experiment. It does not depend on the lattice translations.
* real-space loss: Huber loss of exp - (alpha sim + beta) with alpha, beta solved in closed
  form (least squares) at every step.

Stages: geometry (lattice constants, angles, drift) on the smoothed FFT, then amplitudes,
self/cross factors and z, then translations (registry) in real space, then everything.
Uncertainties: Laplace approximation of the real-space Gaussian likelihood (a lower bound).
"""
import math

import numpy as np
import torch
from scipy import ndimage

from .params import apply_ties, exponential_factors
from .preprocess import level, standardize
from .registry import estimate_registry

# step scale of every variable group in the normalized parametrization
STEP = {"loga": 0.004, "logb": 0.004, "alpha": 0.15, "drift": 0.004, "logA": 0.08, "logs": 0.08,
        "logc": 0.08, "logbeta": 0.08, "loggamma": 0.08, "zeta": 0.1, "frac": 0.02, "gain": 0.05}

STAGES = [
    dict(name="geometry", groups=["loga", "logb", "alpha", "drift", "gain"], loss="fft", smooth=2.0, steps=0.25),
    dict(name="amplitudes", groups=["loga", "logb", "alpha", "drift", "gain", "logA", "logs", "logc", "logbeta",
                                    "loggamma", "zeta"], loss="fft", smooth=1.0, steps=0.25),
    dict(name="registry", groups=["frac"], loss="real", smooth=0.0, steps=0.15),
    dict(name="all", groups=list(STEP), loss="both", smooth=0.5, steps=0.35),
]


def _softplus_inverse(y):
    y = max(float(y), 1e-6)
    return y + math.log(-math.expm1(-y))


class FitVariables:
    """Unconstrained variables of one parameter set (batch of one) of a ParameterSpace."""

    def __init__(self, pspace, params):
        self.pspace = pspace
        system = pspace.system
        p = {k: v.detach().to(torch.float64).cpu().clone() for k, v in params.items()}
        self.base = p
        L, N = pspace.L, pspace.N
        exponential = getattr(pspace, "exponential", False)
        self.exponential = exponential
        self.free = {
            "loga": torch.tensor([not lat.a.is_fixed for lat in system.lattices]),
            "logb": torch.tensor([lat.b is not None and not lat.b.is_fixed for lat in system.lattices]),
            "alpha": torch.tensor([lat.tie is None for lat in system.lattices]),
            "logA": torch.tensor([l != pspace.ref and not lat.amplitude.is_fixed
                                  for l, lat in enumerate(system.lattices)]),
            "logs": torch.tensor([not exponential and not system.s[n].is_fixed for n in range(2, N + 1)],
                                 dtype=torch.bool),
            "logc": torch.tensor([not exponential and not system.c[n].is_fixed for n in range(2, N + 1)],
                                 dtype=torch.bool),
            "logbeta": torch.tensor([exponential and not system.beta.is_fixed]),
            "loggamma": torch.tensor([exponential and not system.gamma.is_fixed]),
            "zeta": torch.tensor([not system.z.is_fixed]),
            # a stripe is invariant along its lines: only its first fractional coordinate matters
            "frac": torch.tensor([[True, lat.lattice_type != "stripe"] for lat in system.lattices]),
            "drift": torch.tensor([pspace.drift_max > 0] * 2),
            "gain": torch.tensor([True]),
        }
        self.init = {
            "loga": torch.log(p["a"][0]), "logb": torch.log(p["b"][0]), "alpha": p["alpha"][0].clone(),
            "logA": torch.log(p["A"][0].clamp_min(1e-8)), "logs": torch.log(p["s"][0, 1:].clamp_min(1e-8)),
            "logc": torch.log(p["c"][0, 1:].clamp_min(1e-8)),
            "logbeta": torch.log(p["beta"][0:1].clamp_min(1e-8)) if exponential else torch.zeros(1, dtype=torch.float64),
            "loggamma": torch.log(p["gamma"][0:1].clamp_min(1e-8)) if exponential else torch.zeros(1, dtype=torch.float64),
            "zeta": torch.tensor([_softplus_inverse(p["z"][0])], dtype=torch.float64),
            "frac": p["frac"][0].clone(), "drift": p["drift"][0].clone(),
            "gain": torch.zeros(1, dtype=torch.float64),
        }
        # normalized displacements u: value = init + STEP * u (only free entries move)
        self.u = {k: torch.zeros_like(v, requires_grad=True) for k, v in self.init.items()}
        self.prior = None
        self.prior_weight = 0.0
        self.prior_skipped = []

    def set_prior(self, scalars, weight=100.0):
        """
        Gaussian prior on the amplitude-type variables (A, s_n, c_n, z), centred at the initial values,
        with the widths of a network posterior: `scalars` is ParameterSpace.decode(...)["scalar"].

        The prior keeps the refinement from drifting along directions that the image does not constrain
        (z against the amplitudes, s_n against c_n). `weight` scales it against the per-pixel likelihood
        (> 1 accounts for correlated, non-white residuals and for STM artifacts that the forward model
        does not include, which bias the amplitudes of a pure likelihood fit). Geometry has no prior.

        No prior is set on a parameter whose network 68 % interval reaches beyond the prior range of the training:
        the network posterior is then truncated by the training range (the image lies outside it, e.g. a measured
        image unlike the synthetic ones), and its estimate would bias the refinement. Those parameters are listed in
        `prior_skipped`.
        """
        names = [lat.name for lat in self.pspace.system.lattices]
        sigma = {k: torch.full_like(v, float("inf")) for k, v in self.init.items()}
        dz_dzeta = 1.0 / (1.0 + math.exp(-float(self.init["zeta"][0])))
        training = {name: prior.bounds() for name, prior, _, _ in self.pspace.scalars}
        self.prior_skipped = []
        for name, (value, t_sd, low, high) in scalars.items():
            lo_bound, hi_bound = training.get(name, (-math.inf, math.inf))
            if low is not None and high is not None and (float(low.reshape(-1)[0]) < lo_bound
                                                         or float(high.reshape(-1)[0]) > hi_bound):
                self.prior_skipped.append(name)
                continue
            sd = float(t_sd.reshape(-1)[0])
            if name.startswith("A."):
                sigma["logA"][names.index(name[2:])] = sd / STEP["logA"]
            elif name[0] in "sc" and name[1:].isdigit():
                sigma["logs" if name[0] == "s" else "logc"][int(name[1:]) - 2] = sd / STEP["log" + name[0]]
            elif name in ("beta", "gamma"):
                sigma["log" + name][0] = sd / STEP["log" + name]
            elif name == "z":
                sigma["zeta"][0] = sd / dz_dzeta / STEP["zeta"]
        self.prior = {k: v for k, v in sigma.items() if torch.isfinite(v).any()}
        self.prior_weight = float(weight)

    def clone(self):
        """Independent copy (same parameter space): refining the copy leaves this one unchanged."""
        other = FitVariables.__new__(FitVariables)
        other.pspace = self.pspace
        other.base = {k: v.clone() for k, v in self.base.items()}
        other.exponential = self.exponential
        other.free = {k: v.clone() for k, v in self.free.items()}
        other.init = {k: v.clone() for k, v in self.init.items()}
        other.u = {k: v.detach().clone().requires_grad_(True) for k, v in self.u.items()}
        other.prior = None if self.prior is None else {k: v.clone() for k, v in self.prior.items()}
        other.prior_weight = self.prior_weight
        other.prior_skipped = list(self.prior_skipped)
        return other

    def prior_penalty(self):
        """0.5 sum (u / sigma)^2 over the variables with a prior."""
        total = torch.zeros((), dtype=torch.float64)
        for k, sigma in (self.prior or {}).items():
            mask = torch.isfinite(sigma) & self.free[k]
            if mask.any():
                total = total + 0.5 * ((self.u[k][mask] / sigma[mask]) ** 2).sum()
        return total

    def value(self, name):
        return self.init[name] + STEP[name] * self.u[name] * self.free[name]

    def physical(self):
        p = dict(self.base)
        p["a"] = torch.exp(self.value("loga"))[None]
        p["b"] = torch.where(self.free["logb"], torch.exp(self.value("logb")), p["a"][0])[None]
        p["alpha"] = self.value("alpha")[None]
        p["A"] = torch.exp(self.value("logA"))[None]
        if self.exponential:
            p["beta"], p["gamma"] = torch.exp(self.value("logbeta")), torch.exp(self.value("loggamma"))
            p["s"], p["c"] = exponential_factors(p["beta"], p["gamma"], self.pspace.N)
        else:
            p["s"] = torch.cat([torch.ones(1, dtype=torch.float64), torch.exp(self.value("logs"))])[None]
            p["c"] = torch.cat([torch.zeros(1, dtype=torch.float64), torch.exp(self.value("logc"))])[None]
        p["z"] = torch.nn.functional.softplus(self.value("zeta"))
        p["frac"] = self.value("frac")[None]
        p["drift"] = self.value("drift")[None]
        return apply_ties(p, self.pspace.ties)

    def gain(self):
        return self.value("gain")[0]

    def parameters(self, groups):
        return [self.u[g] for g in groups if g in self.u and bool(self.free[g].any())]

    def vector(self):
        """Free normalized variables as one vector (for the Laplace approximation)."""
        return torch.cat([self.u[k][self.free[k]] for k in STEP])

    def set_vector(self, vec):
        i = 0
        for k in STEP:
            n = int(self.free[k].sum())
            with torch.no_grad():
                self.u[k][self.free[k]] = vec[i:i + n]
            i += n

    def names(self):
        """(name, group) of every free variable, in the order of vector()."""
        out = []
        lattice_names = [lat.name for lat in self.pspace.system.lattices]
        for k in STEP:
            for row in torch.nonzero(self.free[k], as_tuple=False).tolist():
                if k in ("loga", "logb", "alpha", "logA"):
                    name = f"{k.replace('log', '')}.{lattice_names[row[0]]}"
                elif k in ("logs", "logc"):
                    name = f"{k[3:]}{row[0] + 2}"
                elif k in ("logbeta", "loggamma"):
                    name = k[3:]
                elif k == "frac":
                    name = f"frac.{lattice_names[row[0]]}.{row[1]}"
                elif k == "drift":
                    name = f"drift.e{row[0] + 1}"
                else:
                    name = "z" if k == "zeta" else k
                out.append((name, k))
        return out


class Refiner:
    """Fits the forward model of a SyntheticGenerator to one experimental image (n, n)."""

    def __init__(self, generator, image):
        self.gen = generator
        self.grid = generator.grid
        self.pre = generator.pre
        self.spectrum = generator.spectrum.to("cpu").double()
        exp = torch.as_tensor(image, dtype=torch.float64)[None]
        self.exp = standardize(level(exp, self.pre.plane_order, self.pre.line_level, self.pre.fast_axis),
                               clip=None)[0]
        fx = self.pre.fft
        self.mask = torch.tensor((np.hypot(*np.meshgrid(fx.kx, fx.ky)) > max(0.12, 3 * (fx.kx[1] - fx.kx[0])))
                                 & (np.meshgrid(fx.kx, fx.ky)[0] > 0.08))
        self.power_exp_raw = self._power(self.exp[None])[0].detach()
        # smooth background of the experimental spectrum (peaks removed by a large median filter)
        bg = ndimage.median_filter(self.power_exp_raw.numpy(), size=21, mode="nearest")
        self.background = torch.tensor(ndimage.gaussian_filter(bg, 4.0)).clamp_min(1e-12)
        self._smoothed = {}

    def _power(self, img):
        window = self.pre.fft.window.to(img.dtype)
        F = torch.fft.rfft2(img * window, s=(self.pre.fft.npad, self.pre.fft.npad))
        F = torch.fft.fftshift(F, dim=-2)
        rows = torch.as_tensor(self.pre.fft.rows)
        cols = torch.as_tensor(self.pre.fft.cols)
        return (F.abs() ** 2).index_select(-2, rows).index_select(-1, cols)

    @staticmethod
    def _smooth(power, sigma):
        if sigma <= 0:
            return power
        radius = int(math.ceil(3 * sigma))
        t = torch.arange(-radius, radius + 1, dtype=power.dtype)
        kernel = torch.exp(-0.5 * (t / sigma) ** 2)
        kernel = kernel / kernel.sum()
        x = power[:, None]
        x = torch.nn.functional.conv2d(torch.nn.functional.pad(x, (radius, radius, 0, 0), mode="replicate"),
                                       kernel.view(1, 1, 1, -1))
        x = torch.nn.functional.conv2d(torch.nn.functional.pad(x, (0, 0, radius, radius), mode="replicate"),
                                       kernel.view(1, 1, -1, 1))
        return x[:, 0]

    def simulate(self, variables):
        p = variables.physical()
        fwd = self.gen.pspace.to_forward(p, self.spectrum)
        img = self.spectrum(fwd, self.grid, bandlimit=self.gen.bandlimit, normalize=None, out_dtype=torch.float64)
        img = level(img, self.pre.plane_order, self.pre.line_level, self.pre.fast_axis)
        return img[0]

    def fft_loss(self, sim, variables, smooth):
        if smooth not in self._smoothed:
            self._smoothed[smooth] = (self._smooth(self.power_exp_raw[None], smooth)[0],
                                      self._smooth(self.background[None], smooth)[0])
        power_exp, background = self._smoothed[smooth]
        sim = sim / sim.std().clamp_min(1e-12)
        power_sim = self._smooth(self._power(sim[None]), smooth)[0]
        scale = power_exp[self.mask].mean() / power_sim[self.mask].mean().clamp_min(1e-30)
        model = scale * torch.exp(2 * variables.gain()) * power_sim + background
        diff = torch.log(model) - torch.log(power_exp + 1e-30)
        return (diff[self.mask] ** 2).mean()

    def contrast(self, sim):
        """Least-squares contrast alpha and offset beta of the simulation."""
        s = sim - sim.mean()
        alpha = (s * (self.exp - self.exp.mean())).sum() / (s * s).sum().clamp_min(1e-30)
        beta = self.exp.mean() - alpha * sim.mean()
        return alpha, beta

    def real_loss(self, sim, delta=1.5):
        alpha, beta = self.contrast(sim)
        r = self.exp - (alpha * sim + beta)
        scale = 1.4826 * (r.detach() - r.detach().median()).abs().median().clamp_min(1e-6)
        x = r / scale
        huber = torch.where(x.abs() < delta, 0.5 * x * x, delta * (x.abs() - 0.5 * delta))
        return huber.mean()

    def loss(self, variables, kind, smooth):
        sim = self.simulate(variables)
        if kind == "fft":
            loss = self.fft_loss(sim, variables, smooth)
        elif kind == "real":
            loss = self.real_loss(sim)
        else:
            loss = self.fft_loss(sim, variables, smooth) + 0.5 * self.real_loss(sim)
        if variables.prior:
            # the data terms are per-pixel averages of a negative log-likelihood
            loss = loss + variables.prior_weight * variables.prior_penalty() / self.exp.numel()
        return loss

    def register(self, variables):
        """Initial translations from the off-grid Fourier coefficients of the experiment."""
        p = {k: v.detach() for k, v in variables.physical().items()}
        fwd = self.gen.pspace.to_forward(p, self.spectrum)
        fwd.pop("frac", None)
        frac, score = estimate_registry(self.exp, self.spectrum, fwd, self.grid, window=self.pre.fft.window)
        with torch.no_grad():
            variables.init["frac"] = frac.clone()
            variables.u["frac"].zero_()
        return score

    def polish_registry(self, variables, steps=300, lr=0.05, callback=None):
        """
        Translations only (all other parameters fixed), real-space loss: completes the closed-form registry
        when coincident harmonics (commensurate superstructures) make the Fourier phases ambiguous.
        Returns the real-space loss before and after. callback(stage, step, steps), if given, is called after
        every step (it may raise an exception to stop).
        """
        u = variables.u["frac"]
        optimizer = torch.optim.Adam([u], lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.1 * lr)
        with torch.no_grad():
            before = float(self.loss(variables, "real", 0.0))
        best, best_u = before, u.detach().clone()
        for _ in range(steps):
            optimizer.zero_grad()
            loss = self.loss(variables, "real", 0.0)
            if float(loss.detach()) < best:         # loss of the current translations, before the step
                best, best_u = float(loss.detach()), u.detach().clone()
            loss.backward()
            optimizer.step()
            scheduler.step()
            if callback is not None:
                callback("registry", _ + 1, steps)
        with torch.no_grad():
            final = float(self.loss(variables, "real", 0.0))
        if final < best:
            best, best_u = final, u.detach().clone()
        variables.u["frac"] = best_u.requires_grad_(True)  # never worse than the closed-form registry
        return before, best

    def _finite_loss(self, variables, kind, smooth):
        """The loss, or None if it is not finite or the simulation fails (e.g. parameters driven to extreme
        values, which give a non-finite image)."""
        try:
            loss = self.loss(variables, kind, smooth)
        except RuntimeError:
            return None
        return loss if bool(torch.isfinite(loss.detach())) else None

    @staticmethod
    def _restore(params, values):
        with torch.no_grad():
            for p, v in zip(params, values):
                p.copy_(v)

    def fit(self, variables, iterations=600, lbfgs_steps=8, log=print, callback=None):
        """
        Staged refinement (see STAGES), then a quasi-Newton polish. If a step gives a non-finite loss, the
        parameters of the last finite step are restored and the refinement continues with the next stage.
        callback(stage, step, steps), if given, is called after every optimizer step (it may raise an exception,
        e.g. to cancel the refinement).
        """
        history = []
        for stage in STAGES:
            steps = max(1, int(stage["steps"] * iterations))
            if stage["name"] == "registry":
                score = self.register(variables)
                log(f"  registry correlation score {score:.3f}")
            params = variables.parameters(stage["groups"])
            optimizer = torch.optim.Adam(params, lr=0.1)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.01)
            last_good, loss = [p.detach().clone() for p in params], None
            for it in range(steps):
                optimizer.zero_grad()
                current = self._finite_loss(variables, stage["loss"], stage["smooth"])
                if current is None:
                    self._restore(params, last_good)
                    log(f"  stage {stage['name']}: non-finite loss at step {it}; last finite parameters kept")
                    break
                loss = current
                last_good = [p.detach().clone() for p in params]
                loss.backward()
                optimizer.step()
                scheduler.step()
                if callback is not None:
                    callback(stage["name"], it + 1, steps)
            if loss is not None:
                history.append((stage["name"], float(loss.detach())))
                log(f"  stage {stage['name']:10s} loss {float(loss.detach()):.4f}")
        if lbfgs_steps:
            # quasi-Newton polish of all variables: converges along the flat (amplitude) directions
            params = variables.parameters(list(STEP))
            optimizer = torch.optim.LBFGS(params, lr=1.0, max_iter=20, history_size=20,
                                          line_search_fn="strong_wolfe")

            def closure():
                optimizer.zero_grad()
                loss = self.loss(variables, "both", 0.5)
                loss.backward()
                return loss

            loss = None
            for _ in range(lbfgs_steps):
                before = [p.detach().clone() for p in params]
                try:
                    current = optimizer.step(closure)
                except RuntimeError:
                    current = None
                if current is None or not bool(torch.isfinite(current.detach())) or \
                        self._finite_loss(variables, "both", 0.5) is None:
                    self._restore(params, before)
                    log("  stage lbfgs: non-finite loss; last finite parameters kept")
                    break
                loss = current
                if callback is not None:
                    callback("lbfgs", _ + 1, lbfgs_steps)
            if loss is not None:
                history.append(("lbfgs", float(loss.detach())))
                log(f"  stage {'lbfgs':10s} loss {float(loss.detach()):.4f}")
        return history

    def laplace(self, variables):
        """
        Standard deviations of the free variables (physical units) from the real-space likelihood,
        and the strongest correlations between them. A lower bound: the residual is treated as
        white noise and the model as exact.
        """
        gain_free = variables.free["gain"].clone()
        variables.free["gain"] = torch.zeros_like(gain_free)      # the FFT gain does not enter this likelihood
        vec0 = variables.vector().detach().clone()

        def nll(vec):
            variables_local = variables
            i = 0
            for k in STEP:
                n = int(variables_local.free[k].sum())
                u = variables_local.u[k].detach().clone()
                u[variables_local.free[k]] = vec[i:i + n]
                variables_local.u[k] = u
                i += n
            sim = self.simulate(variables_local)
            alpha, beta = self.contrast(sim)
            r = self.exp - (alpha * sim + beta)
            return 0.5 * (r * r).sum() / float(r.detach().var())

        hessian = torch.autograd.functional.hessian(nll, vec0)
        variables.set_vector(vec0)
        for k in STEP:
            variables.u[k] = variables.u[k].detach().clone().requires_grad_(True)
        # pseudo-inverse of the (symmetrized) Hessian: flat or negative-curvature directions (e.g. a
        # coefficient driven to zero, a lattice seen only through degenerate harmonics) carry no Laplace
        # information; parameters that load mostly on them are reported as unconstrained (std None)
        hessian = 0.5 * (hessian + hessian.T)
        try:
            lam, vec = torch.linalg.eigh(hessian)
        except RuntimeError:
            variables.free["gain"] = gain_free
            return {}
        good = lam > 1e-9 * lam.abs().max().clamp_min(1e-300)
        cov = (vec[:, good] / lam[good]) @ vec[:, good].T
        flat = (vec[:, ~good] ** 2).sum(dim=1) > 0.5
        sd = torch.sqrt(torch.diagonal(cov).clamp_min(0))
        zeta = float(variables.value("zeta")[0].detach())
        names = variables.names()
        out = {}
        for (name, group), s, unconstrained in zip(names, sd.tolist(), flat.tolist()):
            value = s * STEP[group]
            if group == "zeta":                       # z = softplus(zeta)
                value *= 1.0 / (1.0 + math.exp(-zeta))
                unit = "A"
            elif group.startswith("log"):
                unit = "relative"
            elif group == "alpha":
                unit = "deg"
            else:
                unit = "fraction" if group == "frac" else "1"
            out[name] = {"std": None if unconstrained else value, "unit": unit}
            if unconstrained:
                out[name]["note"] = "unconstrained (flat or non-convex direction of the fit)"
        ok = (~flat) & (sd > 0)
        corr = cov / torch.outer(sd, sd).clamp_min(1e-300)
        pairs = []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                if ok[i] and ok[j]:
                    pairs.append((abs(float(corr[i, j])), names[i][0], names[j][0], float(corr[i, j])))
        pairs.sort(reverse=True)
        out["_correlations"] = [{"pair": [a, b], "corr": round(c, 3)} for _, a, b, c in pairs[:12]]
        variables.free["gain"] = gain_free
        return out
