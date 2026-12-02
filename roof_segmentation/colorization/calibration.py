"""Quantitative physics-based calibration of modern RGB -> 1946 B&W degradation."""
import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..datasets.transforms import build_transforms
from .metrics import save_preview_grid


@dataclass(frozen=True)
class CalibratedParams:
    weights: tuple[float, float, float]  # (w_R, w_G, w_B), nonnegative, sum = 1
    downscale_factor: int
    blur_sigma: float
    gamma: float
    gain: float
    offset: float
    noise_std: float

    def to_input_transforms(
        self,
        size: int = 256,
        *,
        channel_jitter: float = 0.1,
        color_jitter_brightness: float = 0.1,
        color_jitter_contrast: float = 0.1,
    ) -> list[dict]:
        """Export fitted physical parameters as a DatasetConfig input_transforms list."""
        ops = []
        if channel_jitter > 0:
            ops.append({"name": "channel_jitter", "amount": round(float(channel_jitter), 4), "train_only": True})
        ops.append({
            "name": "film_grayscale",
            "weights": [round(float(w), 4) for w in self.weights],
            "channels": 1,
        })
        if self.downscale_factor > 1:
            ops.append({
                "name": "downscale",
                "factor": int(self.downscale_factor),
                "restore_size": False,
                "mode": "area",
            })
        if self.blur_sigma > 0.05:
            ops.append({"name": "gaussian_blur", "sigma": round(float(self.blur_sigma), 4)})
        if abs(self.gamma - 1.0) > 1e-3:
            ops.append({"name": "gamma", "gamma": round(float(self.gamma), 4)})
        if abs(self.gain - 1.0) > 1e-3 or abs(self.offset) > 1e-3:
            ops.append({
                "name": "gain",
                "factor": round(float(self.gain), 4),
                "offset": round(float(self.offset), 4),
            })
        if self.noise_std > 1e-4:
            ops.append({"name": "gaussian_noise", "std": round(float(self.noise_std), 4), "train_only": False})
        if self.downscale_factor > 1:
            ops.append({"name": "resize", "size": int(size)})
        if color_jitter_brightness > 0 or color_jitter_contrast > 0:
            ops.append({
                "name": "color_jitter",
                "brightness": round(float(color_jitter_brightness), 4),
                "contrast": round(float(color_jitter_contrast), 4),
                "train_only": True,
            })
        return ops


def _differentiable_gaussian_blur(x: torch.Tensor, sigma: torch.Tensor, radius: int = 6) -> torch.Tensor:
    """Separable reflect-padded Gaussian blur differentiable with respect to sigma."""
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    kernel_1d = torch.exp(-0.5 * (coords / sigma.clamp(min=1e-3)).pow(2))
    kernel_1d = kernel_1d / kernel_1d.sum()
    channels = x.shape[1]
    kx = kernel_1d.view(1, 1, 1, -1).expand(channels, 1, 1, -1)
    ky = kernel_1d.view(1, 1, -1, 1).expand(channels, 1, -1, 1)
    out = F.pad(x, (radius, radius, 0, 0), mode="reflect")
    out = F.conv2d(out, kx, groups=channels)
    out = F.pad(out, (0, 0, radius, radius), mode="reflect")
    return F.conv2d(out, ky, groups=channels)


class Physical1946Model(nn.Module):
    """Differentiable forward degradation model: modern RGB -> deterministic 1946 B&W."""

    def __init__(self, downscale_factor: int = 4, blur_radius: int = 6):
        super().__init__()
        self.downscale_factor = int(downscale_factor)
        self.blur_radius = int(blur_radius)
        # Initialize at standard Rec.601 weights and mild optical blur / identity tone curve.
        self.channel_logits = nn.Parameter(torch.log(torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32)))
        self.raw_sigma = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.log_gamma = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.log_gain = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.offset = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    def weights(self) -> torch.Tensor:
        return torch.softmax(self.channel_logits, dim=0)

    def blur_sigma(self) -> torch.Tensor:
        return F.softplus(self.raw_sigma).clamp(0.05, 3.5)

    def gamma(self) -> torch.Tensor:
        return torch.exp(self.log_gamma).clamp(0.25, 4.0)

    def gain(self) -> torch.Tensor:
        return torch.exp(self.log_gain).clamp(0.25, 4.0)

    def clamped_offset(self) -> torch.Tensor:
        return self.offset.clamp(-0.5, 0.5)

    def forward(self, modern_rgb: torch.Tensor) -> torch.Tensor:
        """Apply channel mix -> area downscale -> Gaussian PSF -> gamma -> gain/offset.

        Returns [N, 1, H // factor, W // factor] in [0, 1].
        """
        w = self.weights().view(1, 3, 1, 1)
        gray = (modern_rgb * w).sum(dim=1, keepdim=True).clamp(0.0, 1.0)
        if self.downscale_factor > 1:
            h, wd = gray.shape[-2] // self.downscale_factor, gray.shape[-1] // self.downscale_factor
            low = F.interpolate(gray, size=(h, wd), mode="area")
        else:
            low = gray
        blurred = _differentiable_gaussian_blur(low, self.blur_sigma(), radius=self.blur_radius)
        toned = self.gain() * blurred.clamp(1e-5, 1.0).pow(self.gamma()) + self.clamped_offset()
        return toned.clamp(0.0, 1.0)


def robust_pixel_loss(pred: torch.Tensor, target: torch.Tensor, delta: float = 0.08) -> torch.Tensor:
    """Smooth Cauchy/Lorentzian M-estimator loss: robust to building-change outliers while keeping
    nonzero gradients on initially mismatched roof colors (unlike hard top-k trimming)."""
    diff = pred - target
    return (delta * delta * torch.log1p((diff / delta).pow(2))).mean()


def trimmed_l1_loss(pred: torch.Tensor, target: torch.Tensor, keep_fraction: float = 0.70) -> torch.Tensor:
    """Per-image trimmed L1 ignoring top (1 - keep_fraction) pixels (building/shadow changes)."""
    if not 0.1 <= keep_fraction <= 1.0:
        raise ValueError("keep_fraction must lie in [0.1, 1.0]")
    errors = (pred - target).abs().flatten(1)
    k = max(1, int(round(errors.shape[1] * keep_fraction)))
    smallest, _ = torch.topk(errors, k, dim=1, largest=False)
    return smallest.mean()


def wasserstein_1d_loss(pred: torch.Tensor, target: torch.Tensor, trim: float = 0.05) -> torch.Tensor:
    """1D Wasserstein distance on central [trim, 1-trim] quantiles (robust to clipped/changed-building outliers)."""
    def _trimmed_w1(a, b, dim):
        sa, _ = torch.sort(a, dim=dim)
        sb, _ = torch.sort(b, dim=dim)
        n = sa.shape[dim]
        cut = int(round(n * trim)) if trim > 0 else 0
        if 0 < cut < n // 2:
            if dim == 0:
                sa, sb = sa[cut:n - cut], sb[cut:n - cut]
            else:
                sa, sb = sa[:, cut:n - cut], sb[:, cut:n - cut]
        return F.l1_loss(sa, sb)

    return 0.5 * (_trimmed_w1(pred.reshape(-1), target.reshape(-1), 0)
                  + _trimmed_w1(pred.flatten(1), target.flatten(1), 1))


def radial_psd(images: torch.Tensor, num_bins: int = 24) -> torch.Tensor:
    """Compute mean log radial 2D FFT power spectral density for [N, 1, H, W] images."""
    _, _, h, w = images.shape
    centered = images - images.mean(dim=(-2, -1), keepdim=True)
    wy = torch.hann_window(h, device=images.device, dtype=images.dtype)[:, None]
    wx = torch.hann_window(w, device=images.device, dtype=images.dtype)[None, :]
    windowed = centered * (wy * wx)[None, None]
    spectrum = torch.fft.fft2(windowed)
    power = (spectrum.real.pow(2) + spectrum.imag.pow(2)) / float(h * w)
    power = torch.fft.fftshift(power, dim=(-2, -1)).mean(dim=(0, 1))

    fy = torch.fft.fftshift(torch.fft.fftfreq(h, device=images.device, dtype=images.dtype))
    fx = torch.fft.fftshift(torch.fft.fftfreq(w, device=images.device, dtype=images.dtype))
    gy, gx = torch.meshgrid(fy, fx, indexing="ij")
    radius = torch.sqrt(gx.pow(2) + gy.pow(2))  # [0, ~0.707], Nyquist = 0.5
    edges = torch.linspace(0.0, 0.5, num_bins + 1, device=images.device, dtype=images.dtype)
    profile = []
    for i in range(num_bins):
        mask = (radius >= edges[i]) & (radius < edges[i + 1])
        if mask.any():
            profile.append(torch.log(power[mask].mean().clamp(min=1e-10)))
        else:
            profile.append(images.new_tensor(math.log(1e-10)))
    return torch.stack(profile)


def radial_psd_loss(pred: torch.Tensor, target: torch.Tensor, num_bins: int = 24, max_freq_frac: float = 0.65) -> torch.Tensor:
    """L1 error on log radial FFT power spectrum up to max_freq_frac * Nyquist (isolates optical blur)."""
    psd_p = radial_psd(pred, num_bins=num_bins)
    psd_t = radial_psd(target, num_bins=num_bins)
    # Skip DC bin 0 (handled by Wasserstein/offset) and optionally high-freq noise floor.
    end = max(2, int(round(num_bins * max_freq_frac)))
    return F.l1_loss(psd_p[1:end], psd_t[1:end])


@torch.no_grad()
def estimate_noise_std(pred_det_low: torch.Tensor, real_low: torch.Tensor, max_std: float = 0.12) -> float:
    """Estimate additive high-frequency film-grain std at low resolution using normalized Laplacian excess variance."""
    kernel = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
                          device=real_low.device, dtype=real_low.dtype) / math.sqrt(20.0)
    k = kernel.view(1, 1, 3, 3)

    def high_freq_var(img):
        lap = F.conv2d(F.pad(img, (1, 1, 1, 1), mode="reflect"), k)
        # Use bottom 60% lowest-gradient pixels per image to avoid sharp building edges.
        gx = (img[:, :, :, 1:] - img[:, :, :, :-1]).abs()
        gy = (img[:, :, 1:, :] - img[:, :, :-1, :]).abs()
        grad = F.pad(gx, (0, 1, 0, 0)) + F.pad(gy, (0, 0, 0, 1))
        flat_vars = []
        for i in range(img.shape[0]):
            thresh = torch.quantile(grad[i].reshape(-1), 0.60)
            mask = grad[i] <= thresh
            vals = lap[i][mask] if mask.any() else lap[i].reshape(-1)
            flat_vars.append(float(vals.pow(2).mean().item()))
        return float(np.median(flat_vars))

    var_real = high_freq_var(real_low)
    var_pred = high_freq_var(pred_det_low)
    excess = max(0.0, var_real - var_pred)
    return float(min(max_std, math.sqrt(excess)))


def fit_1946_degradation(
    modern_rgb: torch.Tensor,
    real_1946: torch.Tensor,
    *,
    downscale_factor: int = 4,
    steps: int = 350,
    lr: float = 0.04,
    keep_fraction: float = 0.70,
    w_trimmed: float = 1.0,
    w_wasserstein: float = 0.25,
    w_psd: float = 0.08,
    device: torch.device | None = None,
) -> tuple[CalibratedParams, dict]:
    """Fit physical 2026->1946 degradation parameters on aligned (modern_rgb, real_1946) pairs.

    modern_rgb: [N, 3, H, W] in [0, 1]
    real_1946:  [N, 1, H, W] in [0, 1]
    """
    if modern_rgb.ndim != 4 or modern_rgb.shape[1] != 3:
        raise ValueError("modern_rgb must have shape [N, 3, H, W]")
    if real_1946.ndim != 4 or real_1946.shape[1] != 1:
        raise ValueError("real_1946 must have shape [N, 1, H, W]")
    if modern_rgb.shape[0] != real_1946.shape[0] or modern_rgb.shape[-2:] != real_1946.shape[-2:]:
        raise ValueError("modern_rgb and real_1946 must match in count and spatial dimensions")

    device = device or modern_rgb.device
    modern = modern_rgb.to(device=device, dtype=torch.float32)
    target_full = real_1946.to(device=device, dtype=torch.float32)
    low_h = target_full.shape[-2] // downscale_factor
    low_w = target_full.shape[-1] // downscale_factor
    target_low = F.interpolate(target_full, size=(low_h, low_w), mode="area") if downscale_factor > 1 else target_full

    model = Physical1946Model(downscale_factor=downscale_factor).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, steps), eta_min=lr * 0.05)

    history = {"initial_loss": None, "final_loss": None}
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        pred_low = model(modern)
        # Scale Cauchy loss by 1/delta so its magnitude matches L1/W1 (~0.01-0.1).
        l_pix = robust_pixel_loss(pred_low, target_low, delta=0.08) / 0.08
        l_w1 = wasserstein_1d_loss(pred_low, target_low)
        l_psd = radial_psd_loss(pred_low, target_low)
        loss = w_trimmed * l_pix + w_wasserstein * l_w1 + w_psd * l_psd
        if step == 0:
            history["initial_loss"] = float(loss.detach().item())
        loss.backward()
        optimizer.step()
        scheduler.step()
    history["final_loss"] = float(loss.detach().item())

    with torch.no_grad():
        pred_det_low = model(modern)
        noise_std = estimate_noise_std(pred_det_low, target_low)
        w = tuple(float(v) for v in model.weights().cpu().tolist())
        params = CalibratedParams(
            weights=w,
            downscale_factor=downscale_factor,
            blur_sigma=float(model.blur_sigma().item()),
            gamma=float(model.gamma().item()),
            gain=float(model.gain().item()),
            offset=float(model.clamped_offset().item()),
            noise_std=noise_std,
        )
    return params, history


@torch.no_grad()
def apply_recipe_transforms(modern_rgb: torch.Tensor, transform_specs: list[dict], seed: int = 42, training: bool = False) -> torch.Tensor:
    """Apply a DatasetConfig input_transforms list to [N, 3, H, W] modern RGB -> [N, 1, H, W] in [0, 1]."""
    # Strip trailing Normalize for metric comparison in [0, 1].
    specs = [dict(s) for s in transform_specs]
    while specs and specs[-1].get("name") == "normalize":
        specs.pop()
    pipeline = build_transforms(specs, shared=False, training=training)
    outputs = []
    for idx in range(modern_rgb.shape[0]):
        img = modern_rgb[idx].clone()
        valid = torch.ones(1, img.shape[-2], img.shape[-1], dtype=torch.bool, device=img.device)
        gen = torch.Generator().manual_seed(seed + idx)
        for transform in pipeline:
            img, valid = transform(img, valid, gen)
        if img.shape[0] == 3:
            w = img.new_tensor([0.299, 0.587, 0.114])[:, None, None]
            img = (img * w).sum(0, keepdim=True)
        outputs.append(img.clamp(0.0, 1.0))
    return torch.stack(outputs, dim=0)


@torch.no_grad()
def evaluate_alignment(
    synth_gray: torch.Tensor,
    real_1946: torch.Tensor,
    *,
    roof_masks: torch.Tensor | None = None,
    downscale_factor: int = 4,
    keep_fraction: float = 0.70,
) -> dict:
    """Compute quantitative alignment metrics between synthetic 1946 and real 1946."""
    if synth_gray.shape[-2:] != real_1946.shape[-2:]:
        synth_gray = F.interpolate(synth_gray, size=real_1946.shape[-2:], mode="bilinear", align_corners=False).clamp(0.0, 1.0)
    low_h = real_1946.shape[-2] // downscale_factor
    low_w = real_1946.shape[-1] // downscale_factor
    synth_low = F.interpolate(synth_gray, size=(low_h, low_w), mode="area") if downscale_factor > 1 else synth_gray
    real_low = F.interpolate(real_1946, size=(low_h, low_w), mode="area") if downscale_factor > 1 else real_1946

    metrics = {
        "trimmed_l1": float(trimmed_l1_loss(synth_gray, real_1946, keep_fraction=keep_fraction).item()),
        "wasserstein_1": float(wasserstein_1d_loss(synth_gray, real_1946).item()),
        "radial_psd_l1_full": float(radial_psd_loss(synth_low, real_low, max_freq_frac=1.0).item()),
        "radial_psd_l1_mid": float(radial_psd_loss(synth_low, real_low, max_freq_frac=0.65).item()),
        "mean_synth": float(synth_gray.mean().item()),
        "mean_real": float(real_1946.mean().item()),
        "std_synth": float(synth_gray.std(unbiased=False).item()),
        "std_real": float(real_1946.std(unbiased=False).item()),
        "mean_abs_diff": float(abs(synth_gray.mean().item() - real_1946.mean().item())),
        "std_abs_diff": float(abs(synth_gray.std(unbiased=False).item() - real_1946.std(unbiased=False).item())),
    }
    if roof_masks is not None and roof_masks.any():
        mask = roof_masks.bool()
        metrics["roof_mean_synth"] = float(synth_gray[mask].mean().item())
        metrics["roof_mean_real"] = float(real_1946[mask].mean().item())
        metrics["roof_mean_abs_diff"] = float(abs(metrics["roof_mean_synth"] - metrics["roof_mean_real"]))
    return metrics


def save_calibration_comparison(
    path,
    modern_rgb: torch.Tensor,
    columns: list[torch.Tensor],
    real_1946: torch.Tensor,
    max_samples: int = 6,
) -> None:
    """Save a multi-column PNG grid: [Modern RGB | recipe_1 | ... | Real 1946]."""
    from PIL import Image
    from pathlib import Path
    from .metrics import _to_uint8_hwc

    n = min(max_samples, modern_rgb.shape[0])
    if n == 0:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pad = 4
    rows = []
    for i in range(n):
        tiles = [_to_uint8_hwc(modern_rgb[i])]
        for col in columns:
            tiles.append(_to_uint8_hwc(col[i]))
        tiles.append(_to_uint8_hwc(real_1946[i]))
        h = tiles[0].shape[0]
        bar = np.full((h, pad, 3), 24, dtype=np.uint8)
        parts = []
        for idx, t in enumerate(tiles):
            if idx > 0:
                parts.append(bar)
            parts.append(t)
        rows.append(np.concatenate(parts, axis=1))
    w = rows[0].shape[1]
    hbar = np.full((pad, w, 3), 24, dtype=np.uint8)
    grid_parts = []
    for idx, r in enumerate(rows):
        if idx > 0:
            grid_parts.append(hbar)
        grid_parts.append(r)
    Image.fromarray(np.concatenate(grid_parts, axis=0)).save(path, format="PNG")
