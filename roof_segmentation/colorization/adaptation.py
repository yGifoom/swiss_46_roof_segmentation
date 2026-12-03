"""Hybrid paired + unpaired real-1946 CycleGAN domain-adaptive colorization engine."""
import itertools
import math
from contextlib import nullcontext
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .color_space import rgb_to_luminance, signed_to_unit, unit_to_signed
from .losses import _gaussian_window
from .metrics import batch_colorization_metrics, save_preview_grid


def structure_consistency_loss(pred_rgb: torch.Tensor, input_gray: torch.Tensor, window_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """1 - SSIM structure term between pred luminance and input gray.

    Invariant to global/local brightness and contrast shifts (so G can fix 1946 haze
    and exposure), while penalizing hallucinated or shifted building edges.
    """
    pred_lum = rgb_to_luminance(pred_rgb.float().clamp(0.0, 1.0))
    ref = input_gray.float().clamp(0.0, 1.0)
    _, _, h, w = pred_lum.shape
    eff_win = min(window_size, h, w)
    if eff_win % 2 == 0:
        eff_win = max(1, eff_win - 1)
    window = _gaussian_window(eff_win, sigma, 1, pred_lum.device, pred_lum.dtype)
    pad = eff_win // 2
    mu_x = F.conv2d(pred_lum, window, padding=pad)
    mu_y = F.conv2d(ref, window, padding=pad)
    var_x = (F.conv2d(pred_lum * pred_lum, window, padding=pad) - mu_x * mu_x).clamp(min=0.0)
    var_y = (F.conv2d(ref * ref, window, padding=pad) - mu_y * mu_y).clamp(min=0.0)
    cov_xy = F.conv2d(pred_lum * ref, window, padding=pad) - mu_x * mu_y
    c3 = (0.03 ** 2) * 0.5
    structure = (cov_xy + c3) / (torch.sqrt(var_x * var_y + 1e-12) + c3)
    return 1.0 - structure.clamp(-1.0, 1.0).mean()


def _set_requires_grad(module: torch.nn.Module, flag: bool) -> None:
    for param in module.parameters():
        param.requires_grad = flag


def _autocast_ctx(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.float16)
    return nullcontext()


@dataclass
class AdaptationModules:
    """Extra networks & optimizers for unpaired real-1946 CycleGAN adaptation."""

    reverse_gen: torch.nn.Module  # F: Modern RGB [-1,1] (3ch) -> 1946 gray [-1,1] (1ch)
    disc_rgb: torch.nn.Module     # D_rgb: unconditional PatchGAN on Modern RGB [-1,1] (3ch)
    disc_1946: torch.nn.Module    # D_1946: unconditional PatchGAN on 1946 gray [-1,1] (1ch)
    opt_f: torch.optim.Optimizer
    opt_d_rgb: torch.optim.Optimizer
    opt_d_1946: torch.optim.Optimizer
    gan_loss: torch.nn.Module
    real_gan_weight: float = 0.25
    cycle_real_weight: float = 5.0
    cycle_modern_weight: float = 5.0
    struct_weight: float = 1.0
    f_gan_weight: float = 0.5
    f_anchor_weight: float = 2.0
    scaler_f: object | None = None
    scaler_d_rgb: object | None = None
    scaler_d_1946: object | None = None

    def to(self, device: torch.device):
        self.reverse_gen.to(device)
        self.disc_rgb.to(device)
        self.disc_1946.to(device)
        self.gan_loss.to(device)
        return self

    def train(self, mode: bool = True):
        self.reverse_gen.train(mode)
        self.disc_rgb.train(mode)
        self.disc_1946.train(mode)
        return self

    def state_dict(self) -> dict:
        return {
            "reverse_gen": self.reverse_gen.state_dict(),
            "disc_rgb": self.disc_rgb.state_dict(),
            "disc_1946": self.disc_1946.state_dict(),
            "opt_f": self.opt_f.state_dict(),
            "opt_d_rgb": self.opt_d_rgb.state_dict(),
            "opt_d_1946": self.opt_d_1946.state_dict(),
            "scaler_f": self.scaler_f.state_dict() if self.scaler_f is not None else None,
            "scaler_d_rgb": self.scaler_d_rgb.state_dict() if self.scaler_d_rgb is not None else None,
            "scaler_d_1946": self.scaler_d_1946.state_dict() if self.scaler_d_1946 is not None else None,
        }

    def load_state_dict(self, state: dict) -> None:
        self.reverse_gen.load_state_dict(state["reverse_gen"])
        self.disc_rgb.load_state_dict(state["disc_rgb"])
        self.disc_1946.load_state_dict(state["disc_1946"])
        self.opt_f.load_state_dict(state["opt_f"])
        self.opt_d_rgb.load_state_dict(state["opt_d_rgb"])
        self.opt_d_1946.load_state_dict(state["opt_d_1946"])
        if self.scaler_f is not None and state.get("scaler_f") is not None:
            self.scaler_f.load_state_dict(state["scaler_f"])
        if self.scaler_d_rgb is not None and state.get("scaler_d_rgb") is not None:
            self.scaler_d_rgb.load_state_dict(state["scaler_d_rgb"])
        if self.scaler_d_1946 is not None and state.get("scaler_d_1946") is not None:
            self.scaler_d_1946.load_state_dict(state["scaler_d_1946"])


def _step_opt(loss, optimizer, parameters, scaler, use_amp: bool, grad_clip: float | None):
    if scaler is not None and use_amp:
        scaler.scale(loss).backward()
        if grad_clip:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, grad_clip)
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        if grad_clip:
            torch.nn.utils.clip_grad_norm_(parameters, grad_clip)
        optimizer.step()


def run_hybrid_colorization_epoch(
    generator,
    paired_loader,
    real_loader,
    device: torch.device,
    adapter,
    criterion,
    opt_g,
    adapt: AdaptationModules,
    *,
    adapt_g_active: bool = True,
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
) -> dict:
    """Run one hybrid training epoch combining paired synthetic-1946 + unpaired real-1946 CycleGAN."""
    use_paired_gan = discriminator is not None and gan_loss is not None and gan_weight > 0
    criterion = criterion.to(device)
    adapt.to(device).train(True)
    generator.train(True)
    if discriminator is not None:
        discriminator.train(True)

    use_amp = bool(amp and device.type == "cuda")
    real_iter = itertools.cycle(real_loader)

    totals = {
        "loss_g": 0.0,
        "loss_l1": 0.0,
        "loss_ssim": 0.0,
        "loss_perceptual": 0.0,
        "loss_gan_g": 0.0,
        "loss_d": 0.0,
        "loss_real_gan": 0.0,
        "loss_cyc_real": 0.0,
        "loss_cyc_modern": 0.0,
        "loss_real_struct": 0.0,
        "loss_f": 0.0,
        "loss_d_rgb": 0.0,
        "loss_d_1946": 0.0,
        "mse": 0.0,
        "l1_rgb": 0.0,
        "ssim": 0.0,
        "ab_mae": 0.0,
        "colorfulness_pred": 0.0,
        "colorfulness_target": 0.0,
    }
    total_pixels = 0

    for batch in paired_loader:
        raw_inputs = batch["input"]
        raw_targets = batch["target"]
        valid = batch["valid"].bool()
        if not valid.any().item():
            continue
        keep = valid.flatten(1).any(dim=1)
        if not keep.all().item():
            raw_inputs, raw_targets, valid = raw_inputs[keep], raw_targets[keep], valid[keep]

        raw_inputs = raw_inputs.to(device, non_blocking=True)
        raw_targets = raw_targets.to(device, non_blocking=True)
        valid = valid.to(device, non_blocking=True)
        pixel_count = int(valid.sum().item())

        # Fetch matched batch size of real unlabeled 1946 patches.
        real_batch = next(real_iter)
        x_real_unit = real_batch["input"].to(device, non_blocking=True)
        bsz = min(raw_inputs.shape[0], x_real_unit.shape[0])
        if x_real_unit.shape[0] > bsz:
            x_real_unit = x_real_unit[:bsz]
        if x_real_unit.shape[-2:] != raw_inputs.shape[-2:]:
            x_real_unit = F.interpolate(x_real_unit, size=raw_inputs.shape[-2:], mode="bilinear", align_corners=False).clamp(0.0, 1.0)

        model_in, L_norm, input_unit = adapter.prepare_input(raw_inputs, input_transforms)
        target_space, target_rgb = adapter.prepare_target(raw_targets, target_transforms)
        target_rgb_signed = unit_to_signed(target_rgb)
        x_real_signed = unit_to_signed(x_real_unit)

        # --- 1. Paired forward through G + Reverse forward through F ---
        with _autocast_ctx(device, use_amp):
            pred_space = generator(model_in)
            fake_1946_signed = adapt.reverse_gen(target_rgb_signed)
        pred_space_f32 = pred_space.float()
        pred_rgb = adapter.decode_to_rgb(pred_space_f32, L_norm)
        fake_1946_f32 = fake_1946_signed.float()
        fake_1946_unit = signed_to_unit(fake_1946_f32)

        # Forward real 1946 through G
        real_in, real_L, _ = adapter.prepare_input(x_real_unit)
        with _autocast_ctx(device, use_amp):
            pred_real_space = generator(real_in)
        pred_real_space_f32 = pred_real_space.float()
        pred_real_rgb = adapter.decode_to_rgb(pred_real_space_f32, real_L)
        pred_real_rgb_signed = unit_to_signed(pred_real_rgb)

        # --- 2. Update Discriminators (D_paired, D_rgb, D_1946) ---
        loss_d_val = 0.0
        if use_paired_gan:
            _set_requires_grad(discriminator, True)
            opt_d.zero_grad(set_to_none=True)
            cond_m = model_in.masked_fill(~valid, 0.0)
            real_m = target_space.masked_fill(~valid, 0.0)
            fake_m = pred_space_f32.detach().masked_fill(~valid, 0.0)
            with _autocast_ctx(device, use_amp):
                loss_d = gan_loss.discriminator_loss(
                    discriminator(cond_m, real_m).float(),
                    discriminator(cond_m, fake_m).float(),
                )
            _step_opt(loss_d, opt_d, discriminator.parameters(), scaler_d, use_amp, grad_clip)
            loss_d_val = float(loss_d.detach().item())

        # D_rgb: real modern RGB vs colorized real 1946
        _set_requires_grad(adapt.disc_rgb, True)
        adapt.opt_d_rgb.zero_grad(set_to_none=True)
        with _autocast_ctx(device, use_amp):
            loss_d_rgb = adapt.gan_loss.discriminator_loss(
                adapt.disc_rgb(target_rgb_signed[:bsz]).float(),
                adapt.disc_rgb(pred_real_rgb_signed.detach()).float(),
            )
        _step_opt(loss_d_rgb, adapt.opt_d_rgb, adapt.disc_rgb.parameters(), adapt.scaler_d_rgb, use_amp, grad_clip)

        # D_1946: real 1946 gray vs F(modern RGB)
        _set_requires_grad(adapt.disc_1946, True)
        adapt.opt_d_1946.zero_grad(set_to_none=True)
        with _autocast_ctx(device, use_amp):
            loss_d_1946 = adapt.gan_loss.discriminator_loss(
                adapt.disc_1946(x_real_signed).float(),
                adapt.disc_1946(fake_1946_f32[:bsz].detach()).float(),
            )
        _step_opt(loss_d_1946, adapt.opt_d_1946, adapt.disc_1946.parameters(), adapt.scaler_d_1946, use_amp, grad_clip)

        # --- 3. Update Reverse Generator F (Modern RGB -> Real-like 1946 Gray) ---
        _set_requires_grad(adapt.disc_1946, False)
        _set_requires_grad(adapt.reverse_gen, True)
        adapt.opt_f.zero_grad(set_to_none=True)
        with _autocast_ctx(device, use_amp):
            f_gan_logits = adapt.disc_1946(fake_1946_signed)
            rec_real_from_f = adapt.reverse_gen(pred_real_rgb_signed.detach())
        l_f_gan = adapt.gan_loss.generator_loss(f_gan_logits.float())
        # Anchor F structurally to domain-randomized synthetic 1946 so geometry never shifts/inverts.
        l_f_anchor = F.l1_loss(fake_1946_unit[valid], input_unit[valid]) + 0.5 * structure_consistency_loss(target_rgb, fake_1946_unit)
        l_f_cyc = F.l1_loss(rec_real_from_f.float(), x_real_signed)
        loss_f = adapt.f_gan_weight * l_f_gan + adapt.f_anchor_weight * l_f_anchor + 0.5 * adapt.cycle_real_weight * l_f_cyc
        if not torch.isfinite(loss_f):
            raise RuntimeError("Nonfinite reverse-generator loss F")
        _step_opt(loss_f, adapt.opt_f, adapt.reverse_gen.parameters(), adapt.scaler_f, use_amp, grad_clip)
        _set_requires_grad(adapt.disc_1946, True)

        # --- 4. Update Forward Generator G (Paired + Real-1946 Adaptation) ---
        opt_g.zero_grad(set_to_none=True)
        recon_loss, comps = criterion(pred_space_f32, target_space, pred_rgb, target_rgb, valid)
        total_g_loss = recon_loss
        loss_gan_g_val = 0.0
        if use_paired_gan:
            _set_requires_grad(discriminator, False)
            cond_m = model_in.masked_fill(~valid, 0.0)
            fake_m = pred_space_f32.masked_fill(~valid, 0.0)
            with _autocast_ctx(device, use_amp):
                loss_gan_g = gan_loss.generator_loss(discriminator(cond_m, fake_m).float())
            loss_gan_g_val = float(loss_gan_g.detach().item())
            total_g_loss = total_g_loss + gan_weight * loss_gan_g

        loss_real_gan_val = 0.0
        loss_cyc_real_val = 0.0
        loss_cyc_mod_val = 0.0
        loss_struct_val = 0.0

        if adapt_g_active:
            _set_requires_grad(adapt.disc_rgb, False)
            _set_requires_grad(adapt.reverse_gen, False)

            # (i) Real-1946 realism adversarial loss against modern RGB distribution
            if adapt.real_gan_weight > 0:
                with _autocast_ctx(device, use_amp):
                    l_real_gan = adapt.gan_loss.generator_loss(adapt.disc_rgb(pred_real_rgb_signed).float())
                loss_real_gan_val = float(l_real_gan.detach().item())
                total_g_loss = total_g_loss + adapt.real_gan_weight * l_real_gan

            # (ii) Real-1946 cycle consistency: F(G(x_real)) ~= x_real
            if adapt.cycle_real_weight > 0:
                with _autocast_ctx(device, use_amp):
                    rec_real_g = adapt.reverse_gen(pred_real_rgb_signed)
                l_cyc_real = F.l1_loss(rec_real_g.float(), x_real_signed)
                loss_cyc_real_val = float(l_cyc_real.detach().item())
                total_g_loss = total_g_loss + adapt.cycle_real_weight * l_cyc_real

            # (iii) Structure/edge preservation on real 1946 (contrast/haze invariant)
            if adapt.struct_weight > 0:
                l_struct = structure_consistency_loss(pred_real_rgb, x_real_unit)
                loss_struct_val = float(l_struct.detach().item())
                total_g_loss = total_g_loss + adapt.struct_weight * l_struct

            # (iv) Modern -> Learned-1946 -> Modern exact RGB supervision: G(F(y_modern)) ~= y_modern
            if adapt.cycle_modern_weight > 0:
                cyc_in, cyc_L, _ = adapter.prepare_input(fake_1946_unit.detach())
                with _autocast_ctx(device, use_amp):
                    cyc_space = generator(cyc_in)
                cyc_space_f32 = cyc_space.float()
                cyc_rgb = adapter.decode_to_rgb(cyc_space_f32, cyc_L)
                mask_sp = torch.broadcast_to(valid, cyc_space_f32.shape)
                l_cyc_mod = F.l1_loss(cyc_space_f32[mask_sp], target_space[mask_sp]) + 0.25 * structure_consistency_loss(cyc_rgb, rgb_to_luminance(target_rgb))
                loss_cyc_mod_val = float(l_cyc_mod.detach().item())
                total_g_loss = total_g_loss + adapt.cycle_modern_weight * l_cyc_mod

        if not torch.isfinite(total_g_loss):
            raise RuntimeError("Nonfinite generator loss in hybrid real-1946 adaptation")
        _step_opt(total_g_loss, opt_g, generator.parameters(), scaler_g, use_amp, grad_clip)

        if use_paired_gan:
            _set_requires_grad(discriminator, True)
        if adapt_g_active:
            _set_requires_grad(adapt.disc_rgb, True)
            _set_requires_grad(adapt.reverse_gen, True)

        # --- 5. Accumulate metrics on paired batch ---
        metrics = batch_colorization_metrics(pred_rgb, target_rgb, valid)
        totals["loss_g"] += float(total_g_loss.detach().item()) * pixel_count
        totals["loss_l1"] += comps["l1"] * pixel_count
        totals["loss_ssim"] += comps["ssim_loss"] * pixel_count
        totals["loss_perceptual"] += comps["perceptual"] * pixel_count
        totals["loss_gan_g"] += loss_gan_g_val * pixel_count
        totals["loss_d"] += loss_d_val * pixel_count
        totals["loss_real_gan"] += loss_real_gan_val * pixel_count
        totals["loss_cyc_real"] += loss_cyc_real_val * pixel_count
        totals["loss_cyc_modern"] += loss_cyc_mod_val * pixel_count
        totals["loss_real_struct"] += loss_struct_val * pixel_count
        totals["loss_f"] += float(loss_f.detach().item()) * pixel_count
        totals["loss_d_rgb"] += float(loss_d_rgb.detach().item()) * pixel_count
        totals["loss_d_1946"] += float(loss_d_1946.detach().item()) * pixel_count
        totals["mse"] += metrics["mse"] * pixel_count
        totals["l1_rgb"] += metrics["l1_rgb"] * pixel_count
        totals["ssim"] += metrics["ssim"] * pixel_count
        totals["ab_mae"] += metrics["ab_mae"] * pixel_count
        totals["colorfulness_pred"] += metrics["colorfulness_pred"] * pixel_count
        totals["colorfulness_target"] += metrics["colorfulness_target"] * pixel_count
        total_pixels += pixel_count

    if total_pixels == 0:
        raise ValueError("Hybrid epoch has no valid pixels")
    averaged = {k: v / total_pixels for k, v in totals.items()}
    averaged["psnr"] = 10.0 * math.log10(1.0 / max(averaged["mse"], 1e-10))
    averaged["pixels"] = total_pixels
    return averaged


@torch.no_grad()
def save_real1946_preview(path, generator, reverse_gen, real_loader, device, adapter, max_samples: int = 6) -> dict:
    """Save [Real 1946 | Colorized G(Real 1946) | Cycle F(G(Real 1946))] grid and return cycle/structure stats."""
    generator.eval()
    reverse_gen.eval()
    inputs, preds, cycles = [], [], []
    cyc_l1_vals, struct_vals = [], []
    for batch in real_loader:
        x_real = batch["input"].to(device)
        real_in, real_L, _ = adapter.prepare_input(x_real)
        pred_space = generator(real_in)
        pred_rgb = adapter.decode_to_rgb(pred_space, real_L)
        rec_real = signed_to_unit(reverse_gen(unit_to_signed(pred_rgb)))
        cyc_l1_vals.append(float(F.l1_loss(rec_real, x_real).item()))
        struct_vals.append(float(structure_consistency_loss(pred_rgb, x_real).item()))
        for idx in range(x_real.shape[0]):
            if len(inputs) >= max_samples:
                break
            inputs.append(x_real[idx].cpu())
            preds.append(pred_rgb[idx].cpu())
            cycles.append(rec_real[idx].cpu())
        if len(inputs) >= max_samples:
            break
    if inputs:
        save_preview_grid(path, inputs, preds, cycles)
    return {
        "real1946_cycle_l1": float(sum(cyc_l1_vals) / max(1, len(cyc_l1_vals))),
        "real1946_struct_loss": float(sum(struct_vals) / max(1, len(struct_vals))),
    }
