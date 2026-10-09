"""Two-branch CNN: real-space image + log|FFT| -> parameters with uncertainties."""
import math

import torch
from torch import nn
import torch.nn.functional as F

PRESETS = {
    "base": dict(stem=32, channels=[64, 128, 256, 384], hidden=[768, 384]),
    "small": dict(stem=16, channels=[32, 64, 128, 192], hidden=[384, 192]),
    "tiny": dict(stem=8, channels=[8, 16, 16, 16], hidden=[32, 32]),
}


def _norm(channels, groups=8):
    return nn.GroupNorm(math.gcd(groups, channels), channels)


class ResBlock(nn.Module):
    """Pre-activation residual block (GroupNorm, GELU, two 3x3 convolutions)."""

    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.n1 = _norm(c_in)
        self.c1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.n2 = _norm(c_out)
        self.c2 = nn.Conv2d(c_out, c_out, 3, padding=1, bias=False)
        self.skip = nn.Identity() if (stride == 1 and c_in == c_out) else \
            nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False)

    def forward(self, x):
        h = self.c1(F.gelu(self.n1(x)))
        h = self.c2(F.gelu(self.n2(h)))
        return h + self.skip(x)


class Encoder(nn.Module):
    """Stem + residual stages (stride 2 each) + global average and max pooling."""

    def __init__(self, in_channels, stem, channels, stem_stride=2, coord_channels=0, blocks=2):
        super().__init__()
        kernel = 5 if stem_stride == 2 else 3
        self.stem = nn.Conv2d(in_channels, stem, kernel, stride=stem_stride, padding=kernel // 2, bias=False)
        self.coord_channels = coord_channels
        stages = []
        previous = stem
        for c in channels:
            layers = [ResBlock(previous + coord_channels, c, stride=2)]
            layers += [ResBlock(c, c) for _ in range(blocks - 1)]
            stages.append(nn.Sequential(*layers))
            previous = c
        self.stages = nn.ModuleList(stages)
        self.norm = _norm(previous)
        self.out_features = 2 * previous

    def forward(self, x, coords=None):
        h = self.stem(x)
        for stage in self.stages:
            if self.coord_channels:
                h = torch.cat([h, F.interpolate(coords, size=h.shape[-2:], mode="bilinear", align_corners=False)], 1)
            h = stage(h)
        h = F.gelu(self.norm(h))
        return torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], dim=1)


class TwoBranchNet(nn.Module):
    """
    Real-space branch (translation invariant: the registry is a nuisance) and FFT branch
    (stride-1 stem for narrow peaks, CoordConv channels re-injected at every stage so that
    absolute peak positions survive the pooling), fused by an MLP.

    Outputs: mu, logvar (B, S) of the z-scored scalars; angle (B, A, 2) mean direction
    vectors and kappa (B, A) von Mises concentrations; aux_mu, aux_logvar (B, X).
    """

    def __init__(self, n_scalar, n_angle, n_aux, preset="base", dropout=0.1, fft_channels=4):
        super().__init__()
        cfg = PRESETS[preset]
        self.n_scalar, self.n_angle, self.n_aux = n_scalar, n_angle, n_aux
        self.preset = preset
        self.real = Encoder(1, cfg["stem"], cfg["channels"], stem_stride=2)
        self.fft = Encoder(fft_channels, cfg["stem"], cfg["channels"], stem_stride=1,
                           coord_channels=fft_channels - 1)
        layers = []
        width = self.real.out_features + self.fft.out_features
        for h in cfg["hidden"]:
            layers += [nn.Linear(width, h), nn.GELU(), nn.Dropout(dropout)]
            width = h
        self.fusion = nn.Sequential(*layers)
        self.head = nn.Linear(width, 2 * n_scalar + 3 * n_angle + 2 * n_aux)

    def forward(self, real, fft):
        h = torch.cat([self.real(real), self.fft(fft, coords=fft[:, 1:])], dim=1)
        out = self.head(self.fusion(h)).float()
        S, A, X = self.n_scalar, self.n_angle, self.n_aux
        mu, logvar = out[:, :S], out[:, S:2 * S].clamp(-12.0, 6.0)
        angle = out[:, 2 * S:2 * S + 2 * A].reshape(-1, A, 2)
        kappa = F.softplus(out[:, 2 * S + 2 * A:2 * S + 3 * A]) + 1e-3
        aux = out[:, 2 * S + 3 * A:]
        return {"mu": mu, "logvar": logvar, "angle": angle, "kappa": kappa,
                "aux_mu": aux[:, :X], "aux_logvar": aux[:, X:].clamp(-12.0, 6.0)}


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
