"""Masked pixel, structural (SSIM), perceptual (VGG), and adversarial losses."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def _broadcast_valid(valid: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    mask = torch.broadcast_to(valid.bool(), reference.shape)
    if not mask.any():
        raise ValueError("Loss has no valid pixels")
    return mask


class MaskedL1Loss(nn.Module):
    """Mean L1 loss computed strictly over valid pixels."""

    def forward(self, pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        mask = _broadcast_valid(valid, pred)
        return F.l1_loss(pred[mask], target[mask])


class MaskedSmoothL1Loss(nn.Module):
    """Mean Huber / Smooth L1 loss computed strictly over valid pixels."""

    def __init__(self, beta: float = 0.1):
        super().__init__()
        self.beta = beta

    def forward(self, pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        mask = _broadcast_valid(valid, pred)
        return F.smooth_l1_loss(pred[mask], target[mask], beta=self.beta)


def _gaussian_window(window_size: int, sigma: float, channels: int, device, dtype) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    kernel_1d = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_2d = kernel_1d[:, None] * kernel_1d[None, :]
    return kernel_2d.expand(channels, 1, window_size, window_size).contiguous()


def ssim_map(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Compute per-pixel SSIM map for [B, C, H, W] images in [0, 1]."""
    _, channels, height, width = pred.shape
    effective_window = min(window_size, height, width)
    if effective_window % 2 == 0:
        effective_window = max(1, effective_window - 1)
    window = _gaussian_window(effective_window, sigma, channels, pred.device, pred.dtype)
    pad = effective_window // 2
    mu_x = F.conv2d(pred, window, padding=pad, groups=channels)
    mu_y = F.conv2d(target, window, padding=pad, groups=channels)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y
    sigma_x2 = (F.conv2d(pred * pred, window, padding=pad, groups=channels) - mu_x2).clamp(min=0.0)
    sigma_y2 = (F.conv2d(target * target, window, padding=pad, groups=channels) - mu_y2).clamp(min=0.0)
    sigma_xy = F.conv2d(pred * target, window, padding=pad, groups=channels) - mu_xy
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    numerator = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    denominator = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    return (numerator / denominator).clamp(-1.0, 1.0)


class MaskedSSIMLoss(nn.Module):
    """Differentiable 1 - SSIM loss on [0, 1] RGB images, masked to valid pixels."""

    def __init__(self, window_size: int = 11, sigma: float = 1.5):
        super().__init__()
        self.window_size = window_size
        self.sigma = sigma

    def forward(self, pred_rgb: torch.Tensor, target_rgb: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        mask = _broadcast_valid(valid, pred_rgb)
        # Replace invalid pixels with target before local convolution so invalid borders don't corrupt neighborhoods.
        safe_pred = torch.where(mask, pred_rgb, target_rgb)
        score = ssim_map(safe_pred, target_rgb, self.window_size, self.sigma)
        return 1.0 - score[mask].mean()


class VGGPerceptualLoss(nn.Module):
    """Multi-scale VGG16 perceptual L1 loss on [0, 1] RGB images."""

    def __init__(self, layer_indices=(3, 8, 15, 22), weights=(1.0, 1.0, 1.0, 1.0)):
        super().__init__()
        try:
            from torchvision import models as tv_models
        except ImportError as error:
            raise ImportError(
                "VGGPerceptualLoss requires torchvision. Install torchvision or set perceptual_weight=0."
            ) from error
        vgg = tv_models.vgg16(weights=tv_models.VGG16_Weights.DEFAULT).features
        max_idx = max(layer_indices)
        self.features = nn.Sequential(*list(vgg.children())[: max_idx + 1]).eval()
        for param in self.features.parameters():
            param.requires_grad = False
        self.layer_indices = tuple(layer_indices)
        self.weights = tuple(weights)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def train(self, mode: bool = True):
        # Keep frozen VGG permanently in eval mode.
        super().train(False)
        return self

    def forward(self, pred_rgb: torch.Tensor, target_rgb: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        mask = _broadcast_valid(valid, pred_rgb)
        safe_pred = torch.where(mask, pred_rgb, target_rgb)
        x = (safe_pred - self.mean) / self.std
        y = (target_rgb - self.mean) / self.std
        loss = pred_rgb.new_zeros(())
        layer_map = dict(zip(self.layer_indices, self.weights))
        for idx, layer in enumerate(self.features):
            x = layer(x)
            with torch.no_grad():
                y = layer(y)
            if idx in layer_map:
                loss = loss + layer_map[idx] * F.l1_loss(x, y)
        return loss / sum(self.weights)


class GANLoss(nn.Module):
    """Adversarial loss supporting LSGAN (stable default), vanilla BCE, and Hinge."""

    def __init__(self, mode: str = "lsgan"):
        super().__init__()
        if mode not in {"lsgan", "bce", "hinge"}:
            raise ValueError(f"Unknown GAN loss mode {mode!r}; choose lsgan, bce or hinge")
        self.mode = mode

    def generator_loss(self, fake_logits: torch.Tensor) -> torch.Tensor:
        if self.mode == "lsgan":
            return F.mse_loss(fake_logits, torch.ones_like(fake_logits))
        if self.mode == "bce":
            return F.binary_cross_entropy_with_logits(fake_logits, torch.ones_like(fake_logits))
        return -fake_logits.mean()

    def discriminator_loss(self, real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
        if self.mode == "lsgan":
            real_loss = F.mse_loss(real_logits, torch.ones_like(real_logits))
            fake_loss = F.mse_loss(fake_logits, torch.zeros_like(fake_logits))
            return 0.5 * (real_loss + fake_loss)
        if self.mode == "bce":
            real_loss = F.binary_cross_entropy_with_logits(real_logits, torch.ones_like(real_logits))
            fake_loss = F.binary_cross_entropy_with_logits(fake_logits, torch.zeros_like(fake_logits))
            return 0.5 * (real_loss + fake_loss)
        real_loss = F.relu(1.0 - real_logits).mean()
        fake_loss = F.relu(1.0 + fake_logits).mean()
        return 0.5 * (real_loss + fake_loss)


class ColorizationLoss(nn.Module):
    """Composable colorization generator loss: pixel L1 + optional SSIM + optional VGG perceptual."""

    def __init__(self, l1_weight: float = 10.0, ssim_weight: float = 0.0,
                 perceptual_weight: float = 0.0, pixel_loss: str = "l1"):
        super().__init__()
        for name, value in (("l1_weight", l1_weight), ("ssim_weight", ssim_weight), ("perceptual_weight", perceptual_weight)):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if l1_weight + ssim_weight + perceptual_weight == 0:
            raise ValueError("At least one reconstruction loss weight must be positive")
        self.l1_weight = l1_weight
        self.ssim_weight = ssim_weight
        self.perceptual_weight = perceptual_weight
        if pixel_loss == "l1":
            self.pixel = MaskedL1Loss()
        elif pixel_loss == "smooth_l1":
            self.pixel = MaskedSmoothL1Loss()
        else:
            raise ValueError("pixel_loss must be 'l1' or 'smooth_l1'")
        self.ssim = MaskedSSIMLoss() if ssim_weight > 0 else None
        self.perceptual = VGGPerceptualLoss() if perceptual_weight > 0 else None

    def forward(self, pred_space: torch.Tensor, target_space: torch.Tensor,
                pred_rgb: torch.Tensor, target_rgb: torch.Tensor, valid: torch.Tensor):
        """Return (total_recon_loss, components_dict)."""
        components = {}
        total = pred_rgb.new_zeros(())
        if self.l1_weight > 0:
            val = self.pixel(pred_space, target_space, valid)
            components["l1"] = float(val.detach().item())
            total = total + self.l1_weight * val
        else:
            components["l1"] = 0.0
        if self.ssim is not None:
            val = self.ssim(pred_rgb, target_rgb, valid)
            components["ssim_loss"] = float(val.detach().item())
            total = total + self.ssim_weight * val
        else:
            components["ssim_loss"] = 0.0
        if self.perceptual is not None:
            val = self.perceptual(pred_rgb, target_rgb, valid)
            components["perceptual"] = float(val.detach().item())
            total = total + self.perceptual_weight * val
        else:
            components["perceptual"] = 0.0
        return total, components
