"""Losses of the parameter network: heteroscedastic Gaussian (beta-NLL) and von Mises NLL."""
import math

import torch


def beta_nll(mu, logvar, target, beta=0.5):
    """
    Gaussian negative log-likelihood weighted by stop-gradient(var)^beta (Seitzer et al. 2022),
    which keeps the means learning where the predicted variance is large. Per-target (S,) mean.
    """
    var = torch.exp(logvar)
    loss = 0.5 * ((target - mu) ** 2 / var + logvar)
    if beta > 0:
        loss = loss * var.detach() ** beta
    return loss.mean(dim=0)


def gaussian_nll(mu, logvar, target):
    """Plain Gaussian NLL per target (S,) (for validation and model selection)."""
    return (0.5 * ((target - mu) ** 2 * torch.exp(-logvar) + logvar + math.log(2 * math.pi))).mean(dim=0)


def von_mises_nll(vec, kappa, psi):
    """
    Von Mises NLL of angles psi (B, A) given mean-direction vectors vec (B, A, 2) and
    concentrations kappa (B, A): -kappa cos(psi - mu) + log(2 pi I0(kappa)).
    """
    direction = vec / vec.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    cos_diff = direction[..., 0] * torch.cos(psi) + direction[..., 1] * torch.sin(psi)
    log_i0 = torch.log(torch.special.i0e(kappa)) + kappa
    return (-kappa * cos_diff + math.log(2 * math.pi) + log_i0).mean(dim=0)


def cosine_loss(vec, psi):
    """1 - cos(psi - mu): warm-up loss of the angle directions."""
    direction = vec / vec.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return (1.0 - direction[..., 0] * torch.cos(psi) - direction[..., 1] * torch.sin(psi)).mean(dim=0)


def total_loss(out, targets, step, beta=0.5, mse_warmup_steps=3000, aux_weight=0.1):
    """Scalar loss and its parts. During the warm-up only the means and directions are fitted."""
    t_scalar = targets["scalar"].float()
    t_angle = targets["angle"].float()
    t_aux = targets["aux"].float()
    parts = {}
    if step < mse_warmup_steps:
        parts["scalar"] = ((out["mu"] - t_scalar) ** 2).mean(dim=0)
        parts["angle"] = cosine_loss(out["angle"], t_angle)
        parts["aux"] = ((out["aux_mu"] - t_aux) ** 2).mean(dim=0) if t_aux.shape[1] else t_aux.new_zeros(0)
    else:
        parts["scalar"] = beta_nll(out["mu"], out["logvar"], t_scalar, beta)
        parts["angle"] = von_mises_nll(out["angle"], out["kappa"], t_angle)
        parts["aux"] = beta_nll(out["aux_mu"], out["aux_logvar"], t_aux, beta) if t_aux.shape[1] else t_aux.new_zeros(0)
    loss = parts["scalar"].sum() + parts["angle"].sum() + aux_weight * parts["aux"].sum()
    return loss, parts
