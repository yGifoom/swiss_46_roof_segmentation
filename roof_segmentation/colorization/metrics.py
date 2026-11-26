"""Colorization quality metrics and visual preview grid export."""
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .color_space import srgb_to_lab
from .losses import ssim_map


@torch.no_grad()
def hasler_colorfulness(rgb: torch.Tensor, valid: torch.Tensor) -> float:
    """Hasler & Suesstrunk (2003) colorfulness index over valid pixels in [0, 1] RGB (scaled 0..255).

    Detects desaturated/sepia collapse when predicted colorfulness drops well below target.
    """
    mask = valid[:, 0].bool()
    if not mask.any():
        return 0.0
    scaled = rgb.clamp(0.0, 1.0) * 255.0
    r = scaled[:, 0][mask]
    g = scaled[:, 1][mask]
    b = scaled[:, 2][mask]
    rg = r - g
    yb = 0.5 * (r + g) - b
    std_root = torch.sqrt(rg.var(unbiased=False) + yb.var(unbiased=False))
    mean_root = torch.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    return float((std_root + 0.3 * mean_root).item())


@torch.no_grad()
def batch_colorization_metrics(pred_rgb: torch.Tensor, target_rgb: torch.Tensor, valid: torch.Tensor) -> dict:
    """Compute masked PSNR, SSIM, RGB L1, Lab chroma MAE, and colorfulness on [0, 1] RGB."""
    pred_rgb = pred_rgb.detach().float().clamp(0.0, 1.0)
    target_rgb = target_rgb.detach().float().clamp(0.0, 1.0)
    valid_bool = valid.bool()
    mask_3 = torch.broadcast_to(valid_bool, pred_rgb.shape)
    pixel_count = int(valid_bool.sum().item())
    if pixel_count == 0:
        raise ValueError("Cannot compute colorization metrics with zero valid pixels")

    diff = pred_rgb[mask_3] - target_rgb[mask_3]
    mse = float(diff.square().mean().item())
    l1_rgb = float(diff.abs().mean().item())
    psnr = 10.0 * math.log10(1.0 / max(mse, 1e-10))

    safe_pred = torch.where(mask_3, pred_rgb, target_rgb)
    ssim_val = float(ssim_map(safe_pred, target_rgb)[mask_3].mean().item())

    pred_lab = srgb_to_lab(pred_rgb)
    target_lab = srgb_to_lab(target_rgb)
    mask_ab = torch.broadcast_to(valid_bool, pred_lab[:, 1:].shape)
    ab_mae = float((pred_lab[:, 1:][mask_ab] - target_lab[:, 1:][mask_ab]).abs().mean().item())

    return {
        "mse": mse,
        "l1_rgb": l1_rgb,
        "psnr": psnr,
        "ssim": ssim_val,
        "ab_mae": ab_mae,
        "colorfulness_pred": hasler_colorfulness(pred_rgb, valid_bool),
        "colorfulness_target": hasler_colorfulness(target_rgb, valid_bool),
        "pixels": pixel_count,
    }


def _to_uint8_hwc(tensor: torch.Tensor) -> np.ndarray:
    tensor = tensor.detach().cpu().float().clamp(0.0, 1.0)
    if tensor.shape[0] == 1:
        tensor = tensor.expand(3, -1, -1)
    return (tensor[:3].permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)


def save_preview_grid(path: Path, inputs: list[torch.Tensor], predictions: list[torch.Tensor],
                      targets: list[torch.Tensor] | None = None, pad: int = 4) -> None:
    """Save a horizontal [Input | Colorized | Target] PNG grid for visual inspection."""
    if not inputs:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, (inp, pred) in enumerate(zip(inputs, predictions)):
        tiles = [_to_uint8_hwc(inp), _to_uint8_hwc(pred)]
        if targets is not None:
            tiles.append(_to_uint8_hwc(targets[index]))
        height = max(t.shape[0] for t in tiles)
        # Pad tiles horizontally with dark separator bars.
        bar = np.full((height, pad, 3), 24, dtype=np.uint8)
        row_parts = []
        for col_idx, tile in enumerate(tiles):
            if col_idx > 0:
                row_parts.append(bar)
            row_parts.append(tile)
        rows.append(np.concatenate(row_parts, axis=1))
    width = rows[0].shape[1]
    hbar = np.full((pad, width, 3), 24, dtype=np.uint8)
    grid_parts = []
    for row_idx, row in enumerate(rows):
        if row_idx > 0:
            grid_parts.append(hbar)
        grid_parts.append(row)
    grid = np.concatenate(grid_parts, axis=0)
    Image.fromarray(grid).save(path, format="PNG")
