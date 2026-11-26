"""Modular aerial image colorization models, losses, metrics, and training engine."""
from .color_space import (
    denormalize_lab,
    denormalize_with_transforms,
    lab_to_srgb,
    normalize_lab,
    rgb_to_luminance,
    signed_to_unit,
    srgb_to_lab,
    unit_to_signed,
)
from .engine import ColorizationAdapter, run_colorization_epoch, save_colorization_checkpoint
from .losses import (
    ColorizationLoss,
    GANLoss,
    MaskedL1Loss,
    MaskedSSIMLoss,
    MaskedSmoothL1Loss,
    VGGPerceptualLoss,
    ssim_map,
)
from .metrics import batch_colorization_metrics, hasler_colorfulness, save_preview_grid
from .models import (
    COLORIZERS,
    DISCRIMINATORS,
    ColorizationGenerator,
    PatchGANDiscriminator,
    ResNetUNetColorizer,
    UNetColorizer,
    build_colorizer,
    build_discriminator,
)

__all__ = [
    "COLORIZERS",
    "DISCRIMINATORS",
    "ColorizationAdapter",
    "ColorizationGenerator",
    "ColorizationLoss",
    "GANLoss",
    "MaskedL1Loss",
    "MaskedSSIMLoss",
    "MaskedSmoothL1Loss",
    "PatchGANDiscriminator",
    "ResNetUNetColorizer",
    "UNetColorizer",
    "VGGPerceptualLoss",
    "batch_colorization_metrics",
    "build_colorizer",
    "build_discriminator",
    "denormalize_lab",
    "denormalize_with_transforms",
    "hasler_colorfulness",
    "lab_to_srgb",
    "normalize_lab",
    "rgb_to_luminance",
    "run_colorization_epoch",
    "save_colorization_checkpoint",
    "save_preview_grid",
    "signed_to_unit",
    "srgb_to_lab",
    "ssim_map",
    "unit_to_signed",
]
