"""Identifiability of the model parameters from one image: Fisher information and Cramer-Rao bounds.

For white noise of standard deviation `noise` (in units of the std of the clean image) the Fisher
matrix of the parameters theta is F = J^T J / sigma^2, with J = d(image)/d(theta). The contrast
scale and offset of the image are nuisance parameters (included in J and marginalized). The
Cramer-Rao bound sqrt((F^-1)_ii) is the best standard deviation any unbiased estimator can reach,
and F^-1 normalized to unit diagonal gives the correlations (degeneracies) between parameters.
"""
import numpy as np
import torch

from .refine import FitVariables
from .torch_spectral import TorchSpectrum


def fisher_analysis(generator, params, noise=0.2, projected=False, include_geometry=True):
    """
    Cramer-Rao bounds (physical units: relative for log parameters, deg, A) and correlations.

    Parameters
    ----------
    generator : SyntheticGenerator (its grid and band limit are used)
    params : physical parameter set (batch of one), e.g. ParameterSpace.from_dict(...)
    noise : white-noise std relative to the std of the clean image
    projected : use HarmonicStructure.projected() (each order adds only new harmonics)
    """
    ps = generator.pspace
    structure = generator.structure.projected() if projected else generator.structure
    spectrum = TorchSpectrum(structure, [lat.lattice_type for lat in ps.system.lattices],
                             kappa=ps.system.kappa, cross_weights=ps.system.cross_weights).double()
    variables = FitVariables(ps, params)
    groups = ["logA", "logs", "logc", "logbeta", "loggamma", "zeta"] + (["loga", "logb", "alpha"] if include_geometry
                                                                      else [])
    for g in list(variables.free):
        if g not in groups:
            variables.free[g] = torch.zeros_like(variables.free[g])
    names = variables.names()
    vec0 = variables.vector().detach().clone()

    def image(vec):
        i = 0
        for k in variables.u:
            n = int(variables.free[k].sum())
            if n:
                u = torch.zeros_like(variables.u[k])
                u[variables.free[k]] = vec[i:i + n]
                variables.u[k] = u
                i += n
        fwd = ps.to_forward(variables.physical(), spectrum)
        return spectrum(fwd, generator.grid, bandlimit=generator.bandlimit, normalize=None,
                        out_dtype=torch.float64)[0].flatten()

    with torch.no_grad():
        img0 = image(vec0)
        h = 1e-3                                       # central differences in normalized units (float64)
        columns = []
        for j in range(len(vec0)):
            step = torch.zeros_like(vec0)
            step[j] = h
            columns.append((image(vec0 + step) - image(vec0 - step)) / (2 * h))
        J = torch.stack(columns, dim=1)                                        # (pixels, P)
    J = torch.cat([J, img0[:, None], torch.ones_like(img0)[:, None]], dim=1)  # contrast scale, offset
    sigma = noise * img0.std()
    F = J.T @ J / sigma ** 2
    cov = torch.linalg.inv(F)[:len(names), :len(names)]
    sd = torch.sqrt(torch.diagonal(cov))
    corr = (cov / torch.outer(sd, sd)).numpy()
    from .refine import STEP
    zeta = float(variables.value("zeta")[0].detach())
    bounds = {}
    for (name, group), s in zip(names, sd.tolist()):
        value = s * STEP[group]
        if group == "zeta":
            value /= 1.0 + np.exp(-zeta)
        bounds[name] = value
    return {"names": [n for n, _ in names], "crlb": bounds, "correlation": corr}


def strongest_correlations(result, n=10):
    names, corr = result["names"], result["correlation"]
    pairs = [(abs(corr[i, j]), names[i], names[j], corr[i, j])
             for i in range(len(names)) for j in range(i + 1, len(names))]
    pairs.sort(reverse=True)
    return [(a, b, round(float(c), 3)) for _, a, b, c in pairs[:n]]
