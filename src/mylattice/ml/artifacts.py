"""Realistic STM artifacts applied to batches of clean standardized images (torch).

Amplitudes are in units of the standard deviation of the clean image. All random
numbers are drawn from the given torch.Generator (on its own device) and moved to the
device of the images, so that a seeded CPU generator reproduces a batch anywhere.

No pointwise nonlinear contrast change is applied: it would create harmonics that are
indistinguishable from the self/cross terms s_n, c_n of the model.
"""
import math

import torch


class ArtifactModel:
    """
    Artifacts configured by the `artifacts` section of the config (see the NiBr2 example).

    Applied in this order: multiplicative inhomogeneity, adsorbates, vacancies, tip change,
    plane and bow, 1/f noise, scan-line offsets, line glitches, white noise, quantization.
    The scan drift is not applied here: it is exact in the synthesis (q -> M^T q).
    """

    def __init__(self, spec, grid, fast_axis="x"):
        self.spec = spec or {}
        self.grid = grid
        self.fast_axis = fast_axis

    def strength(self, step):
        """Artifact strength at a training step (linear ramp from `start` to 1)."""
        ramp = self.spec.get("strength_ramp")
        if not ramp:
            return 1.0
        start, steps = float(ramp.get("start", 0.3)), int(ramp.get("steps", 10000))
        return min(1.0, start + (1.0 - start) * step / max(steps, 1))

    # --- random helpers (drawn on the generator device, moved to `device`) ---

    @staticmethod
    def _uniform(gen, shape, low, high, device):
        u = torch.rand(shape, generator=gen, device=gen.device)
        return (low + (high - low) * u).to(device)

    @staticmethod
    def _normal(gen, shape, device):
        return torch.randn(shape, generator=gen, device=gen.device).to(device)

    def _active(self, gen, n, name, device):
        prob = float(self.spec.get(name, {}).get("prob", 1.0))
        return (torch.rand(n, generator=gen, device=gen.device) < prob).to(device)

    # --- artifacts ---

    def apply(self, img, gen, strength=1.0):
        """Return noisy images (B, n, n) and a dict of per-image nuisance levels."""
        B, H, W = img.shape
        dev, dtype = img.device, img.dtype
        spec = self.spec
        info = {}
        t = torch.linspace(-1.0, 1.0, W, device=dev, dtype=dtype)
        Y, X = torch.meshgrid(t, t, indexing="ij")

        if "inhomogeneity" in spec:
            s = spec["inhomogeneity"]
            amp = self._uniform(gen, (B,), *s.get("amp", [0.0, 0.3]), dev) * self._active(gen, B, "inhomogeneity", dev)
            field = torch.nn.functional.interpolate(self._normal(gen, (B, 1, 4, 4), dev), size=(H, W),
                                                    mode="bicubic", align_corners=True)[:, 0]
            img = img * (1.0 + strength * amp[:, None, None] * field)

        for name, sign in (("adsorbates", 1.0), ("vacancies", -1.0)):
            if name in spec:
                img = img + strength * self._blobs(gen, B, H, W, spec[name], sign, dev, dtype, name)

        if "tip_change" in spec:
            img = self._tip_change(img, gen, spec["tip_change"], strength)

        if "plane" in spec:
            s = spec["plane"]
            slope = self._uniform(gen, (B, 2), -1.0, 1.0, dev) * self._uniform(gen, (B, 1), *s.get("slope", [0, 3]), dev)
            bow = self._uniform(gen, (B, 2), -1.0, 1.0, dev) * self._uniform(gen, (B, 1), *s.get("bow", [0, 1]), dev)
            img = img + slope[:, 0, None, None] * X + slope[:, 1, None, None] * Y \
                + bow[:, 0, None, None] * X * X + bow[:, 1, None, None] * Y * Y

        if "pink_noise" in spec:
            s = spec["pink_noise"]
            amp = self._uniform(gen, (B,), *s.get("std", [0.0, 0.5]), dev) * self._active(gen, B, "pink_noise", dev)
            beta = self._uniform(gen, (B,), *s.get("exponent", [1.0, 2.5]), dev)
            img = img + strength * amp[:, None, None] * self._pink(gen, B, H, W, beta, dev, dtype)
            info["pink_noise"] = amp

        if "line_jitter" in spec:
            # lateral shift of every scan line along the fast axis: streaks along k_slow through every peak
            s = spec["line_jitter"]
            amp = self._uniform(gen, (B,), *s.get("std_px", [0.0, 0.5]), dev) * self._active(gen, B, "line_jitter", dev)
            rho = self._uniform(gen, (B,), *s.get("ar", [0.0, 0.9]), dev)
            shift = strength * self._ar1(gen, B, H, rho, dev) * amp[:, None]                   # (B, lines) pixels
            img = self._shift_lines(img, shift)
            info["line_jitter"] = amp

        if "line_gain" in spec:
            # multiplicative contrast fluctuation from line to line
            s = spec["line_gain"]
            amp = self._uniform(gen, (B,), *s.get("std", [0.0, 0.2]), dev) * self._active(gen, B, "line_gain", dev)
            rho = self._uniform(gen, (B,), *s.get("ar", [0.0, 0.9]), dev)
            gain = 1.0 + strength * self._ar1(gen, B, H, rho, dev) * amp[:, None]
            img = img * (gain[:, :, None] if self.fast_axis == "x" else gain[:, None, :])

        if "line_offsets" in spec:
            s = spec["line_offsets"]
            amp = self._uniform(gen, (B,), *s.get("std", [0.0, 0.5]), dev) * self._active(gen, B, "line_offsets", dev)
            rho = self._uniform(gen, (B,), *s.get("ar", [0.0, 0.95]), dev)
            offsets = self._ar1(gen, B, H, rho, dev) * amp[:, None]
            img = img + strength * (offsets[:, :, None] if self.fast_axis == "x" else offsets[:, None, :])
            info["line_offsets"] = amp

        if "line_glitches" in spec:
            img = img + strength * self._glitches(gen, B, H, W, spec["line_glitches"], dev, dtype)

        if "white_noise" in spec:
            s = spec["white_noise"]
            low, high = s.get("std", [0.02, 0.6])
            # log-uniform noise level: scale-free between nearly clean and very noisy scans
            amp = torch.exp(self._uniform(gen, (B,), math.log(low), math.log(high), dev))
            noise = self._normal(gen, (B, H, W), dev).to(dtype)
            if "lowpass_px" in s:
                # band-limited noise (feedback bandwidth, upsampled renderings), renormalized
                sigma = self._uniform(gen, (B,), *s["lowpass_px"], dev)
                noise = self._gaussian_blur(noise, sigma)
                noise = noise / noise.std(dim=(1, 2), keepdim=True).clamp_min(1e-12)
            img = img + strength * amp[:, None, None] * noise
            info["white_noise"] = amp

        if "render_blur" in spec:
            s = spec["render_blur"]
            sigma = self._uniform(gen, (B,), *s.get("sigma_px", [0.0, 0.6]), dev) * self._active(gen, B, "render_blur", dev)
            img = self._gaussian_blur(img, sigma)

        if "quantize" in spec:
            img = self._quantize(img, gen, spec["quantize"])
        return img, info

    def _blobs(self, gen, B, H, W, s, sign, dev, dtype, name):
        """Separable anisotropic Gaussian blobs (smeared along the fast axis)."""
        n_max = int(s.get("count", [0, 8])[1])
        if n_max == 0:
            return torch.zeros(B, H, W, device=dev, dtype=dtype)
        count = torch.floor(self._uniform(gen, (B,), s.get("count", [0, 8])[0], n_max + 1, dev))
        active = self._active(gen, B, name, dev)
        exists = (torch.arange(n_max, device=dev)[None, :] < count[:, None]) & active[:, None]
        radius = self._uniform(gen, (B, n_max), *s.get("radius", [1.5, 6.0]), dev) / self.grid.dx
        smear = self._uniform(gen, (B, n_max), *s.get("smear", [1.0, 1.0]), dev)
        if sign > 0:
            height = self._uniform(gen, (B, n_max), *s.get("height", [-2.0, 6.0]), dev)
        else:
            height = -self._uniform(gen, (B, n_max), *s.get("depth", [0.5, 2.0]), dev)
        x0 = self._uniform(gen, (B, n_max), 0, W, dev)
        y0 = self._uniform(gen, (B, n_max), 0, H, dev)
        sx, sy = (radius * smear, radius) if self.fast_axis == "x" else (radius, radius * smear)
        px = torch.arange(W, device=dev, dtype=dtype)
        py = torch.arange(H, device=dev, dtype=dtype)
        gx = torch.exp(-0.5 * ((px[None, None, :] - x0[..., None]) / sx[..., None]) ** 2)      # (B, n, W)
        gy = torch.exp(-0.5 * ((py[None, None, :] - y0[..., None]) / sy[..., None]) ** 2)      # (B, n, H)
        gy = gy * (height * exists)[..., None]
        return torch.bmm(gy.transpose(1, 2), gx)

    def _tip_change(self, img, gen, s, strength):
        """From a random scan line on: gain change and extra blur."""
        B, H, W = img.shape
        dev = img.device
        active = self._active(gen, B, "tip_change", dev)
        row = torch.floor(self._uniform(gen, (B,), 0.1 * H, 0.9 * H, dev))
        gain = 1.0 + strength * (self._uniform(gen, (B,), *s.get("gain", [0.6, 1.4]), dev) - 1.0)
        blur = strength * self._uniform(gen, (B,), *s.get("extra_blur", [0.0, 0.8]), dev)
        ky = 2 * math.pi * torch.fft.fftfreq(H, d=self.grid.dx, device=dev)
        kx = 2 * math.pi * torch.fft.rfftfreq(W, d=self.grid.dx, device=dev)
        k2 = ky[:, None] ** 2 + kx[None, :] ** 2
        blurred = torch.fft.irfft2(torch.fft.rfft2(img) * torch.exp(-0.5 * blur[:, None, None] ** 2 * k2),
                                   s=(H, W))
        lines = torch.arange(H, device=dev)[None, :] >= row[:, None]                           # (B, H)
        mask = (lines & active[:, None])
        mask = mask[:, :, None] if self.fast_axis == "x" else mask[:, None, :]
        return torch.where(mask, gain[:, None, None] * blurred, img)

    @staticmethod
    def _gaussian_blur(img, sigma_px):
        """Gaussian blur of every image with its own width sigma_px (B,), in pixels (FFT, periodic)."""
        H, W = img.shape[-2:]
        ky = 2 * math.pi * torch.fft.fftfreq(H, device=img.device)
        kx = 2 * math.pi * torch.fft.rfftfreq(W, device=img.device)
        k2 = ky[:, None] ** 2 + kx[None, :] ** 2
        filt = torch.exp(-0.5 * sigma_px[:, None, None] ** 2 * k2)
        return torch.fft.irfft2(torch.fft.rfft2(img) * filt, s=(H, W))

    def _shift_lines(self, img, shift):
        """Shift every scan line by `shift` pixels (B, lines) along the fast axis (Fourier shift)."""
        if self.fast_axis != "x":
            return self._shift_lines_x(img.transpose(1, 2), shift).transpose(1, 2)
        return self._shift_lines_x(img, shift)

    @staticmethod
    def _shift_lines_x(img, shift):
        W = img.shape[-1]
        k = 2 * math.pi * torch.fft.rfftfreq(W, device=img.device)
        phase = torch.exp(-1j * k[None, None, :] * shift[..., None].to(torch.float32))
        mean = img.mean(dim=-1, keepdim=True)
        return torch.fft.irfft(torch.fft.rfft(img - mean, dim=-1) * phase, n=W, dim=-1) + mean

    def _pink(self, gen, B, H, W, beta, dev, dtype):
        """Unit-variance noise with power spectrum ~ 1/|k|^beta."""
        white = self._normal(gen, (B, H, W), dev).to(dtype)
        ky = torch.fft.fftfreq(H, device=dev)
        kx = torch.fft.rfftfreq(W, device=dev)
        k = torch.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)
        k[0, 0] = 1.0
        filt = k[None] ** (-0.5 * beta[:, None, None])
        filt[:, 0, 0] = 0.0
        noise = torch.fft.irfft2(torch.fft.rfft2(white) * filt, s=(H, W))
        return noise / noise.std(dim=(1, 2), keepdim=True).clamp_min(1e-12)

    def _ar1(self, gen, B, n, rho, dev):
        """Unit-variance AR(1) sequences (B, n) with coefficients rho (B,)."""
        eps = self._normal(gen, (B, n), dev)
        k = torch.arange(64, device=dev, dtype=eps.dtype)
        kernel = rho[:, None] ** k[None, :] * torch.sqrt(1.0 - rho[:, None] ** 2)            # (B, 64)
        padded = torch.nn.functional.pad(eps[None], (63, 0))                                  # (1, B, n + 63)
        out = torch.nn.functional.conv1d(padded, kernel.flip(-1)[:, None, :], groups=B)       # (1, B, n)
        out = out[0]
        return out / out.std(dim=1, keepdim=True).clamp_min(1e-12)

    def _glitches(self, gen, B, H, W, s, dev, dtype):
        """Short bright/dark segments along scan lines."""
        g_max = int(s.get("count", [1, 40])[1])
        count = torch.floor(self._uniform(gen, (B,), s.get("count", [1, 40])[0], g_max + 1, dev))
        exists = (torch.arange(g_max, device=dev)[None, :] < count[:, None]) & self._active(gen, B, "line_glitches", dev)[:, None]
        line = torch.floor(self._uniform(gen, (B, g_max), 0, H, dev)).long()
        start = self._uniform(gen, (B, g_max), 0, W, dev)
        length = self._uniform(gen, (B, g_max), *s.get("length_px", [5, 200]), dev)
        sign = torch.where(self._uniform(gen, (B, g_max), 0, 1, dev) < 0.5, -1.0, 1.0)
        amp = sign * self._uniform(gen, (B, g_max), *s.get("amp", [1.0, 8.0]), dev) * exists
        pos = torch.arange(W, device=dev, dtype=dtype)
        segment = ((pos[None, None] >= start[..., None]) & (pos[None, None] < (start + length)[..., None])).to(dtype)
        onehot = torch.nn.functional.one_hot(line, H).to(dtype)                               # (B, g, H)
        out = torch.bmm(onehot.transpose(1, 2), amp[..., None] * segment)                     # (B, H, W)
        return out if self.fast_axis == "x" else out.transpose(1, 2)

    def _quantize(self, img, gen, s):
        """8-bit-like quantization between clipped intensity quantiles (as in rendered images)."""
        B = img.shape[0]
        dev = img.device
        active = self._active(gen, B, "quantize", dev)
        levels = float(s.get("levels", 256))
        clip = self._uniform(gen, (B,), *s.get("clip_frac", [0.0, 0.01]), dev)
        flat = img.flatten(1)
        sample = flat[:, ::max(1, flat.shape[1] // 4096)].sort(dim=1).values             # (B, m)
        m = sample.shape[1]
        low = sample.gather(1, (clip * (m - 1)).long()[:, None])[:, 0]
        high = sample.gather(1, ((1 - clip) * (m - 1)).long()[:, None])[:, 0]
        scale = (high - low).clamp_min(1e-12)
        q = torch.round((img.clamp(low[:, None, None], high[:, None, None]) - low[:, None, None])
                        / scale[:, None, None] * (levels - 1))
        quantized = q / (levels - 1) * scale[:, None, None] + low[:, None, None]
        return torch.where(active[:, None, None], quantized, img)
