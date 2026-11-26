"""Differentiable sRGB <-> CIE Lab conversions and tensor scaling helpers."""
import torch

from ..datasets.transforms import Normalize


def rgb_to_luminance(image: torch.Tensor) -> torch.Tensor:
    """Convert 1-channel or 3-channel [..., C, H, W] image in [0, 1] to 1-channel luminance."""
    channels = image.shape[-3]
    if channels == 1:
        return image
    if channels == 3:
        weights = image.new_tensor([0.299, 0.587, 0.114]).view(3, 1, 1)
        return (image * weights).sum(dim=-3, keepdim=True)
    raise ValueError(f"Expected 1 or 3 channels, got {channels}")


def denormalize_with_transforms(image: torch.Tensor, transforms) -> torch.Tensor:
    """Invert trailing Normalize transforms to recover [0, 1] values."""
    result = image
    for transform in reversed(transforms):
        if not isinstance(transform, Normalize):
            break
        mean = transform.mean.to(device=result.device, dtype=result.dtype)
        std = transform.std.to(device=result.device, dtype=result.dtype)
        result = result * std + mean
    return result.clamp(0.0, 1.0)


def srgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    """Convert sRGB tensor in [0, 1] (shape [..., 3, H, W]) to CIE L*a*b* (D65).

    L* lies in [0, 100]; a* and b* lie roughly in [-110, 110].
    """
    if rgb.shape[-3] != 3:
        raise ValueError(f"srgb_to_lab expects 3 channels, got {rgb.shape[-3]}")
    rgb = rgb.clamp(0.0, 1.0)
    linear = torch.where(
        rgb <= 0.04045,
        rgb / 12.92,
        ((rgb + 0.055) / 1.055).clamp(min=1e-12).pow(2.4),
    )
    r, g, b = linear.unbind(dim=-3)
    # sRGB to CIE XYZ (D65 reference white: Xn=0.95047, Yn=1.0, Zn=1.08883)
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883
    xyz = torch.stack((x, y, z), dim=-3)

    delta = 6.0 / 29.0
    threshold = delta ** 3
    f = torch.where(
        xyz > threshold,
        xyz.clamp(min=threshold).pow(1.0 / 3.0),
        xyz / (3.0 * delta * delta) + 4.0 / 29.0,
    )
    fx, fy, fz = f.unbind(dim=-3)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b_ch = 200.0 * (fy - fz)
    return torch.stack((L, a, b_ch), dim=-3)


def lab_to_srgb(lab: torch.Tensor) -> torch.Tensor:
    """Convert CIE L*a*b* (D65, shape [..., 3, H, W]) to sRGB in [0, 1]."""
    if lab.shape[-3] != 3:
        raise ValueError(f"lab_to_srgb expects 3 channels, got {lab.shape[-3]}")
    L, a, b_ch = lab.unbind(dim=-3)
    fy = (L + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - b_ch / 200.0
    f = torch.stack((fx, fy, fz), dim=-3)

    delta = 6.0 / 29.0
    xyz = torch.where(
        f > delta,
        f.pow(3.0),
        3.0 * delta * delta * (f - 4.0 / 29.0),
    )
    x, y, z = xyz.unbind(dim=-3)
    x = x * 0.95047
    z = z * 1.08883

    r = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z
    g = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z
    b = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z
    linear = torch.stack((r, g, b), dim=-3).clamp(0.0, 1.0)

    srgb = torch.where(
        linear <= 0.0031308,
        12.92 * linear,
        1.055 * linear.clamp(min=1e-12).pow(1.0 / 2.4) - 0.055,
    )
    return srgb.clamp(0.0, 1.0)


def normalize_lab(lab: torch.Tensor) -> torch.Tensor:
    """Scale CIE Lab to roughly [-1, 1]: L in [0, 100] -> [-1, 1], ab / 110."""
    L, a, b_ch = lab.unbind(dim=-3)
    return torch.stack((L / 50.0 - 1.0, (a / 110.0).clamp(-1.0, 1.0), (b_ch / 110.0).clamp(-1.0, 1.0)), dim=-3)


def denormalize_lab(lab_norm: torch.Tensor) -> torch.Tensor:
    """Invert normalize_lab back to CIE Lab scale."""
    L, a, b_ch = lab_norm.unbind(dim=-3)
    return torch.stack(((L + 1.0) * 50.0, a * 110.0, b_ch * 110.0), dim=-3)


def unit_to_signed(tensor: torch.Tensor) -> torch.Tensor:
    """Map [0, 1] -> [-1, 1]."""
    return tensor * 2.0 - 1.0


def signed_to_unit(tensor: torch.Tensor) -> torch.Tensor:
    """Map [-1, 1] -> [0, 1]."""
    return ((tensor + 1.0) * 0.5).clamp(0.0, 1.0)
