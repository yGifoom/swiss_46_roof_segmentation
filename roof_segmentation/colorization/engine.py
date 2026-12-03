"""Colorization training/validation engine with optional Pix2Pix PatchGAN and AMP."""
import math
import random
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np
import torch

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
from .metrics import batch_colorization_metrics, save_preview_grid


@dataclass(frozen=True)
class ColorizationAdapter:
    """Bridge dataset tensors to Lab or RGB generator/discriminator inputs and outputs."""

    color_space: str = "lab"  # "lab" or "rgb"
    predict_luminance: bool = False  # Lab only: False predicts (a,b); True predicts (L,a,b)
    in_channels: int = 1

    def __post_init__(self):
        if self.color_space not in {"lab", "rgb"}:
            raise ValueError("color_space must be 'lab' or 'rgb'")
        if self.in_channels not in {1, 3}:
            raise ValueError("in_channels must be 1 or 3")

    @property
    def out_channels(self) -> int:
        if self.color_space == "lab" and not self.predict_luminance:
            return 2
        return 3

    @property
    def discriminator_in_channels(self) -> int:
        return self.in_channels + self.out_channels

    def prepare_input(self, raw_input: torch.Tensor, input_transforms=()) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Return (model_input in [-1,1], L_norm or None, input_unit in [0,1])."""
        input_unit = denormalize_with_transforms(raw_input.float(), input_transforms)
        gray_unit = rgb_to_luminance(input_unit)
        if self.color_space == "lab":
            L_norm = normalize_lab(srgb_to_lab(gray_unit.expand(-1, 3, -1, -1)))[:, :1]
            model_in = L_norm if self.in_channels == 1 else L_norm.expand(-1, 3, -1, -1)
            return model_in, L_norm, gray_unit
        if self.in_channels == 1:
            model_in = unit_to_signed(gray_unit)
        elif input_unit.shape[1] == 1:
            model_in = unit_to_signed(input_unit.expand(-1, 3, -1, -1))
        else:
            model_in = unit_to_signed(input_unit)
        return model_in, None, gray_unit

    def prepare_target(self, raw_target: torch.Tensor, target_transforms=()) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (target_space in [-1,1], target_rgb in [0,1])."""
        target_rgb = denormalize_with_transforms(raw_target.float(), target_transforms)
        if target_rgb.shape[1] != 3:
            raise ValueError(f"Colorization target must have 3 RGB channels, got {target_rgb.shape[1]}")
        if self.color_space == "lab":
            lab_norm = normalize_lab(srgb_to_lab(target_rgb))
            target_space = lab_norm if self.predict_luminance else lab_norm[:, 1:]
            return target_space, target_rgb
        return unit_to_signed(target_rgb), target_rgb

    def decode_to_rgb(self, pred_space: torch.Tensor, L_norm: torch.Tensor | None) -> torch.Tensor:
        """Convert generator output pred_space in [-1,1] back to sRGB in [0,1]."""
        pred_space = pred_space.float()
        if self.color_space == "lab":
            if self.predict_luminance:
                lab_norm = pred_space
            else:
                if L_norm is None:
                    raise ValueError("L_norm is required to decode Lab (a,b) predictions")
                lab_norm = torch.cat((L_norm.float(), pred_space), dim=1)
            return lab_to_srgb(denormalize_lab(lab_norm))
        return signed_to_unit(pred_space)


def _set_requires_grad(module: torch.nn.Module, flag: bool) -> None:
    for param in module.parameters():
        param.requires_grad = flag


def _autocast_ctx(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.float16)
    return nullcontext()


def run_colorization_epoch(
    generator,
    loader,
    device: torch.device,
    adapter: ColorizationAdapter,
    criterion,
    *,
    opt_g=None,
    discriminator=None,
    opt_d=None,
    gan_loss=None,
    gan_weight: float = 0.0,
    amp: bool = False,
    scaler_g=None,
    scaler_d=None,
    grad_clip: float | None = None,
    input_transforms=(),
    target_transforms=(),
    preview_path=None,
    preview_samples: int = 6,
) -> dict:
    """Run one training or validation epoch for colorization (with optional PatchGAN)."""
    training = opt_g is not None
    use_gan = discriminator is not None and gan_loss is not None and gan_weight > 0
    if training and use_gan and opt_d is None:
        raise ValueError("opt_d is required when training with a discriminator")

    criterion = criterion.to(device)
    generator.train(training)
    if discriminator is not None:
        discriminator.train(training)

    totals = {
        "loss_g": 0.0,
        "loss_l1": 0.0,
        "loss_ssim": 0.0,
        "loss_perceptual": 0.0,
        "loss_gan_g": 0.0,
        "loss_d": 0.0,
        "mse": 0.0,
        "l1_rgb": 0.0,
        "ssim": 0.0,
        "ab_mae": 0.0,
        "colorfulness_pred": 0.0,
        "colorfulness_target": 0.0,
    }
    total_pixels = 0
    preview_in, preview_pred, preview_tgt = [], [], []
    use_amp = bool(amp and device.type == "cuda")

    with torch.set_grad_enabled(training):
        for batch in loader:
            raw_inputs = batch["input"]
            raw_targets = batch["target"]
            valid = batch["valid"].bool()
            if not valid.any().item():
                continue
            keep = valid.flatten(1).any(dim=1)
            if not keep.all().item():
                raw_inputs = raw_inputs[keep]
                raw_targets = raw_targets[keep]
                valid = valid[keep]
            if raw_inputs.shape[-2:] != raw_targets.shape[-2:]:
                raise ValueError(
                    f"Colorization expects equal input/target resolution; got {tuple(raw_inputs.shape[-2:])} vs {tuple(raw_targets.shape[-2:])}"
                )

            raw_inputs = raw_inputs.to(device, non_blocking=True)
            raw_targets = raw_targets.to(device, non_blocking=True)
            valid = valid.to(device, non_blocking=True)
            pixel_count = int(valid.sum().item())

            model_in, L_norm, input_unit = adapter.prepare_input(raw_inputs, input_transforms)
            target_space, target_rgb = adapter.prepare_target(raw_targets, target_transforms)

            # 1. Generator forward pass
            with _autocast_ctx(device, use_amp):
                pred_space = generator(model_in)
            if pred_space.shape != target_space.shape:
                raise ValueError(f"Generator returned {tuple(pred_space.shape)}, expected {tuple(target_space.shape)}")
            pred_space_f32 = pred_space.float()
            pred_rgb = adapter.decode_to_rgb(pred_space_f32, L_norm)

            # 2. Optional Discriminator update
            loss_d_val = 0.0
            if training and use_gan:
                _set_requires_grad(discriminator, True)
                opt_d.zero_grad(set_to_none=True)
                cond_masked = model_in.masked_fill(~valid, 0.0)
                real_masked = target_space.masked_fill(~valid, 0.0)
                fake_masked = pred_space_f32.detach().masked_fill(~valid, 0.0)
                with _autocast_ctx(device, use_amp):
                    real_logits = discriminator(cond_masked, real_masked)
                    fake_logits = discriminator(cond_masked, fake_masked)
                    loss_d = gan_loss.discriminator_loss(real_logits.float(), fake_logits.float())
                if not torch.isfinite(loss_d):
                    raise RuntimeError("Nonfinite discriminator loss")
                if scaler_d is not None and use_amp:
                    scaler_d.scale(loss_d).backward()
                    if grad_clip:
                        scaler_d.unscale_(opt_d)
                        torch.nn.utils.clip_grad_norm_(discriminator.parameters(), grad_clip)
                    scaler_d.step(opt_d)
                    scaler_d.update()
                else:
                    loss_d.backward()
                    if grad_clip:
                        torch.nn.utils.clip_grad_norm_(discriminator.parameters(), grad_clip)
                    opt_d.step()
                loss_d_val = float(loss_d.detach().item())

            # 3. Generator loss & update
            if training:
                opt_g.zero_grad(set_to_none=True)
            recon_loss, comps = criterion(pred_space_f32, target_space, pred_rgb, target_rgb, valid)
            loss_gan_g_val = 0.0
            total_g_loss = recon_loss
            if use_gan:
                if training:
                    _set_requires_grad(discriminator, False)
                cond_masked = model_in.masked_fill(~valid, 0.0)
                fake_masked_g = pred_space_f32.masked_fill(~valid, 0.0)
                with _autocast_ctx(device, use_amp):
                    fake_logits_g = discriminator(cond_masked, fake_masked_g)
                loss_gan_g = gan_loss.generator_loss(fake_logits_g.float())
                loss_gan_g_val = float(loss_gan_g.detach().item())
                total_g_loss = recon_loss + gan_weight * loss_gan_g

            if not torch.isfinite(total_g_loss):
                raise RuntimeError("Nonfinite generator loss; check learning rate and normalization")
            if training:
                if scaler_g is not None and use_amp:
                    scaler_g.scale(total_g_loss).backward()
                    if grad_clip:
                        scaler_g.unscale_(opt_g)
                        torch.nn.utils.clip_grad_norm_(generator.parameters(), grad_clip)
                    scaler_g.step(opt_g)
                    scaler_g.update()
                else:
                    total_g_loss.backward()
                    if grad_clip:
                        torch.nn.utils.clip_grad_norm_(generator.parameters(), grad_clip)
                    opt_g.step()
                if use_gan:
                    _set_requires_grad(discriminator, True)

            # 4. Metrics & optional preview capture
            metrics = batch_colorization_metrics(pred_rgb, target_rgb, valid)
            totals["loss_g"] += float(total_g_loss.detach().item()) * pixel_count
            totals["loss_l1"] += comps["l1"] * pixel_count
            totals["loss_ssim"] += comps["ssim_loss"] * pixel_count
            totals["loss_perceptual"] += comps["perceptual"] * pixel_count
            totals["loss_gan_g"] += loss_gan_g_val * pixel_count
            totals["loss_d"] += loss_d_val * pixel_count
            totals["mse"] += metrics["mse"] * pixel_count
            totals["l1_rgb"] += metrics["l1_rgb"] * pixel_count
            totals["ssim"] += metrics["ssim"] * pixel_count
            totals["ab_mae"] += metrics["ab_mae"] * pixel_count
            totals["colorfulness_pred"] += metrics["colorfulness_pred"] * pixel_count
            totals["colorfulness_target"] += metrics["colorfulness_target"] * pixel_count
            total_pixels += pixel_count

            if preview_path is not None and len(preview_in) < preview_samples:
                remaining = preview_samples - len(preview_in)
                for idx in range(min(remaining, input_unit.shape[0])):
                    preview_in.append(input_unit[idx].detach().cpu())
                    preview_pred.append(pred_rgb[idx].detach().cpu())
                    preview_tgt.append(target_rgb[idx].detach().cpu())

    if total_pixels == 0:
        raise ValueError("Epoch has no valid pixels")

    averaged = {key: value / total_pixels for key, value in totals.items()}
    # Global PSNR computed from epoch-wide valid-pixel MSE for exactness.
    averaged["psnr"] = 10.0 * math.log10(1.0 / max(averaged["mse"], 1e-10))
    averaged["pixels"] = total_pixels
    if preview_path is not None and preview_in:
        save_preview_grid(preview_path, preview_in, preview_pred, preview_tgt)
    return averaged


def save_colorization_checkpoint(
    path,
    generator,
    opt_g,
    epoch: int,
    best_score: float,
    config: dict,
    loaders,
    *,
    discriminator=None,
    opt_d=None,
    sched_g=None,
    sched_d=None,
    scaler_g=None,
    scaler_d=None,
    adaptation=None,
) -> None:
    """Atomic checkpoint replacement preserving generator, discriminator, adaptation, and RNG states."""
    payload = {
        "generator": generator.state_dict(),
        "optimizer_g": opt_g.state_dict(),
        "discriminator": discriminator.state_dict() if discriminator is not None else None,
        "optimizer_d": opt_d.state_dict() if opt_d is not None else None,
        "scheduler_g": sched_g.state_dict() if sched_g is not None else None,
        "scheduler_d": sched_d.state_dict() if sched_d is not None else None,
        "scaler_g": scaler_g.state_dict() if scaler_g is not None else None,
        "scaler_d": scaler_d.state_dict() if scaler_d is not None else None,
        "adaptation": adaptation.state_dict() if adaptation is not None else None,
        "epoch": epoch,
        "best_score": best_score,
        "config": config,
        "torch_rng": torch.get_rng_state(),
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "loader_rng": [loader.generator.get_state() for loader in loaders],
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
