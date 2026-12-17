"""Quantitatively fit a 2026->1946 degradation recipe on aligned train-split pairs.

Fetches matching 1946 historical footprints via swisstopo WMS (cached on disk),
fits spectral RGB sensitivity weights, Gaussian optical blur, gamma/gain/offset
tone curve, and low-resolution film grain std, then compares Rec.601, hand-tuned,
and calibrated recipes on held-out calibration pairs.

Example:
  python calibrate_1946_recipe.py \\
    --catalog data/swissimage_20000/manifest.jsonl \\
    --samples 60 \\
    --cache-dir data/cache_1946_calibration \\
    --compare-recipe configs/datasets/colorization_1946_custom.json \\
    --output-recipe configs/datasets/colorization_1946_calibrated.json \\
    --report-dir runs/calibration_1946
"""
import argparse
import json
import os
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from roof_segmentation.colorization import (
    apply_recipe_transforms,
    evaluate_alignment,
    fit_1946_degradation,
    radial_psd,
    save_calibration_comparison,
)
from roof_segmentation.datasets.catalog import read_catalog
from roof_segmentation.datasets.readers import reader_for
from roof_segmentation.datasets.transforms import resize
from roof_segmentation.viewer.service import WMSProvider


def _fetch_or_load_1946(scene, bounds, size: int, provider: WMSProvider, cache_dir: Path | None):
    """Return (gray_1hw [0,1], coverage_fraction) for scene's exact LV95 footprint."""
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        img_path = cache_dir / f"{scene.id}_{size}.png"
        meta_path = cache_dir / f"{scene.id}_{size}.json"
        if img_path.is_file() and meta_path.is_file():
            meta = json.loads(meta_path.read_text())
            with Image.open(img_path) as img:
                arr = np.array(img.convert("L"), dtype=np.float32) / 255.0
            return torch.from_numpy(arr)[None], float(meta["coverage"])

    patch = provider.fetch("1946", bounds, (size, size))
    coverage = float(patch.valid.float().mean().item())
    gray = patch.image.mean(dim=0, keepdim=True).clamp(0.0, 1.0)
    if cache_dir is not None:
        arr = (gray[0].numpy() * 255.0).round().astype(np.uint8)
        Image.fromarray(arr).save(cache_dir / f"{scene.id}_{size}.png", format="PNG")
        (cache_dir / f"{scene.id}_{size}.json").write_text(json.dumps({"coverage": coverage, "bounds": list(bounds)}))
    return gray, coverage


def _load_modern_and_roof(scene, size: int):
    modern_asset = scene.images["modern"]
    raw = reader_for(modern_asset).read(modern_asset).float() / modern_asset.scale
    rgb = resize(raw[:3].clamp(0.0, 1.0), size)
    roof = None
    auto_mask = scene.masks.get("automatic")
    if auto_mask is not None:
        try:
            lbl = reader_for(auto_mask).read(auto_mask)
            lbl = resize(lbl.float(), size, mode="nearest")
            # Classes 1 (contour) and 2 (interior) represent roofs; ignore 255.
            roof = ((lbl == 1) | (lbl == 2))
        except Exception:
            roof = None
    return rgb, roof


def _maybe_save_diagnostic_plots(report_dir: Path, params, evaluated_tensors: dict, real_eval: torch.Tensor, downscale_factor: int):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # 1. Luminance histogram overlay
    ax = axes[0]
    bins = np.linspace(0.0, 1.0, 50)
    ax.hist(real_eval.numpy().ravel(), bins=bins, density=True, alpha=0.35, color="black", label="Real 1946")
    for label, tensor in evaluated_tensors.items():
        ax.hist(tensor.numpy().ravel(), bins=bins, density=True, histtype="step", linewidth=2.0, label=label)
    ax.set_title("Luminance Distribution (Eval Pairs)")
    ax.set_xlabel("Pixel Intensity [0, 1]")
    ax.set_ylabel("Density")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # 2. Radial 2D FFT Power Spectrum at low resolution
    ax = axes[1]
    low_h = real_eval.shape[-2] // downscale_factor
    low_w = real_eval.shape[-1] // downscale_factor
    real_low = F.interpolate(real_eval, size=(low_h, low_w), mode="area") if downscale_factor > 1 else real_eval
    freqs = np.linspace(0.0, 0.5, 24)[1:]
    ax.plot(freqs, radial_psd(real_low)[1:].numpy(), color="black", linewidth=2.5, label="Real 1946")
    for label, tensor in evaluated_tensors.items():
        t_low = F.interpolate(tensor, size=(low_h, low_w), mode="area") if downscale_factor > 1 else tensor
        ax.plot(freqs, radial_psd(t_low)[1:].numpy(), linewidth=1.8, linestyle="--", label=label)
    ax.set_title("Radial 2D FFT Power Spectrum")
    ax.set_xlabel("Normalized Spatial Frequency (cycles/px)")
    ax.set_ylabel("Log Power")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # 3. Fitted RGB spectral sensitivity vs. Rec.601
    ax = axes[2]
    x = np.arange(3)
    width = 0.35
    ax.bar(x - width / 2, [0.299, 0.587, 0.114], width, label="Rec.601 (standard)", color="#94a3b8")
    ax.bar(x + width / 2, list(params.weights), width, label="Fitted 1946 film", color="#d97706")
    ax.set_xticks(x)
    ax.set_xticklabels(["Red (w_R)", "Green (w_G)", "Blue (w_B)"])
    ax.set_ylim(0, 1.0)
    ax.set_title("Spectral Sensitivity Weights")
    ax.set_ylabel("Weight (sums to 1)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out_path = report_dir / "calibration_diagnostics.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Quantitatively calibrate 2026->1946 degradation recipe")
    parser.add_argument("--catalog", type=Path,
                        default=Path(os.environ.get("ROOF_DATA_ROOT", "data/swissimage_20000")) / "manifest.jsonl",
                        help="Path to SWISSIMAGE manifest.jsonl or catalog.json (uses train split only)")
    parser.add_argument("--samples", type=int, default=60, help="Number of aligned train scenes to collect (default: 60)")
    parser.add_argument("--size", type=int, default=256, help="Working resolution matching colorizer training (default: 256)")
    parser.add_argument("--downscale-factor", type=int, default=4, help="Downscale factor to match ~1 m/px 1946 (default: 4)")
    parser.add_argument("--steps", type=int, default=350, help="Optimization steps (default: 350)")
    parser.add_argument("--keep-fraction", type=float, default=0.70, help="Fraction of unchanged pixels kept in trimmed L1 (default: 0.70)")
    parser.add_argument("--channel-jitter", type=float, default=0.10, help="Train-only RGB channel sensitivity jitter in exported recipe")
    parser.add_argument("--color-jitter", type=float, default=0.10, help="Train-only brightness/contrast jitter in exported recipe")
    parser.add_argument("--cache-dir", type=Path, help="Directory to cache fetched 1946 WMS patches for fast re-runs")
    parser.add_argument("--compare-recipe", type=Path, help="Optional hand-crafted DatasetConfig JSON to benchmark against")
    parser.add_argument("--output-recipe", type=Path, default=Path("configs/datasets/colorization_1946_calibrated.json"),
                        help="Output DatasetConfig JSON path")
    parser.add_argument("--report-dir", type=Path, default=Path("runs/calibration_1946"),
                        help="Directory for calibration_report.json and comparison images")
    parser.add_argument("--min-coverage", type=float, default=0.95, help="Minimum 1946 WMS valid pixel coverage (default: 0.95)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--offline", action="store_true", help="Use cached/local 1946 images only (disable WMS)")
    args = parser.parse_args()

    if args.samples < 4:
        parser.error("samples must be at least 4 (to split into fit and held-out calibration check)")
    if args.size % args.downscale_factor != 0:
        parser.error("size must be divisible by downscale-factor")

    scenes = [
        s for s in read_catalog(args.catalog)
        if s.split == "train" and "modern" in s.images
        and (s.images["modern"].bounds is not None or "1946" in s.images)
    ]
    if not scenes:
        parser.error("No train scenes with EPSG:2056 bounds (or local 1946 source) found in catalog")

    rng = random.Random(args.seed)
    rng.shuffle(scenes)

    provider = WMSProvider(enabled=not args.offline)
    modern_list, real_list, roof_list, used_ids = [], [], [], []
    print(f"Collecting {args.samples} aligned (modern, 1946) train-split pairs...", flush=True)
    for scene in scenes:
        if len(modern_list) >= args.samples:
            break
        try:
            if "1946" in scene.images:
                asset_46 = scene.images["1946"]
                raw_46 = reader_for(asset_46).read(asset_46).float() / asset_46.scale
                gray_46 = resize(raw_46.mean(dim=0, keepdim=True).clamp(0.0, 1.0), args.size)
                coverage = 1.0
            else:
                bounds = scene.images["modern"].bounds
                gray_46, coverage = _fetch_or_load_1946(scene, bounds, args.size, provider, args.cache_dir)
            if coverage < args.min_coverage:
                continue
            rgb, roof = _load_modern_and_roof(scene, args.size)
            modern_list.append(rgb)
            real_list.append(gray_46)
            roof_list.append(roof if roof is not None else torch.zeros(1, args.size, args.size, dtype=torch.bool))
            used_ids.append(scene.id)
            if len(modern_list) % 10 == 0 or len(modern_list) == args.samples:
                print(f"  Collected {len(modern_list)}/{args.samples} pairs (last: {scene.id})", flush=True)
        except (OSError, ValueError) as error:
            print(f"  Skipping {scene.id}: {error}", flush=True)

    if len(modern_list) < 4:
        raise RuntimeError(f"Only collected {len(modern_list)} valid pairs; need at least 4 to calibrate")

    modern_all = torch.stack(modern_list, dim=0)
    real_all = torch.stack(real_list, dim=0)
    roof_all = torch.stack(roof_list, dim=0)

    n_eval = max(1, len(modern_list) // 4)
    n_fit = len(modern_list) - n_eval
    modern_fit, modern_eval = modern_all[:n_fit], modern_all[n_fit:]
    real_fit, real_eval = real_all[:n_fit], real_all[n_fit:]
    roof_eval = roof_all[n_fit:] if roof_all[n_fit:].any() else None

    print(f"Fitting physical 1946 forward model on {n_fit} pairs ({n_eval} held-out for evaluation)...", flush=True)
    params, history = fit_1946_degradation(
        modern_fit, real_fit,
        downscale_factor=args.downscale_factor,
        steps=args.steps,
        keep_fraction=args.keep_fraction,
    )
    print(
        f"Fitted params: weights(R,G,B)={[round(w, 4) for w in params.weights]}, "
        f"blur_sigma={params.blur_sigma:.3f}, gamma={params.gamma:.3f}, "
        f"gain={params.gain:.3f}, offset={params.offset:+.4f}, noise_std={params.noise_std:.4f}",
        flush=True,
    )

    # Export calibrated DatasetConfig recipe
    calibrated_transforms = params.to_input_transforms(
        size=args.size,
        channel_jitter=args.channel_jitter,
        color_jitter_brightness=args.color_jitter,
        color_jitter_contrast=args.color_jitter,
    )
    try:
        catalog_ref = Path(
            os.path.relpath(args.catalog.expanduser().resolve(), args.output_recipe.expanduser().resolve().parent)
        ).as_posix()
    except ValueError:
        catalog_ref = str(args.catalog.expanduser().resolve())
    recipe = {
        "catalog": catalog_ref,
        "task": "colorization",
        "input_source": "modern",
        "pairing": "self",
        "size": [args.size, args.size],
        "shared_transforms": [
            {"name": "flip", "horizontal": 0.5, "vertical": 0.5},
            {"name": "rotate90"},
        ],
        "input_transforms": calibrated_transforms,
        "target_transforms": [],
        "seed": args.seed,
    }
    args.output_recipe.parent.mkdir(parents=True, exist_ok=True)
    args.output_recipe.write_text(json.dumps(recipe, indent=2) + "\n")

    # Benchmark recipes on the held-out calibration pairs (deterministic eval mode!)
    candidates = {
        "rec601_baseline": [{"name": "grayscale"}],
    }
    if args.compare_recipe and args.compare_recipe.is_file():
        comp_cfg = json.loads(args.compare_recipe.read_text())
        candidates[args.compare_recipe.stem] = comp_cfg["input_transforms"]
    candidates["calibrated_1946"] = calibrated_transforms

    eval_metrics = {}
    eval_tensors = {}
    print("\nHeld-out calibration comparison (lower is better):", flush=True)
    print(f"{'Recipe':<28} {'W1-CDF':>8} {'TrimL1':>8} {'PSD-L1':>8} {'|dMean|':>8} {'|dRoof|':>8}", flush=True)
    for name, transforms in candidates.items():
        synth = apply_recipe_transforms(modern_eval, transforms, seed=args.seed, training=False)
        metrics = evaluate_alignment(
            synth, real_eval, roof_masks=roof_eval,
            downscale_factor=args.downscale_factor, keep_fraction=args.keep_fraction,
        )
        eval_metrics[name] = metrics
        eval_tensors[name] = synth
        roof_str = f"{metrics['roof_mean_abs_diff']:.4f}" if "roof_mean_abs_diff" in metrics else "   n/a"
        print(
            f"{name:<28} {metrics['wasserstein_1']:>8.4f} {metrics['trimmed_l1']:>8.4f} "
            f"{metrics['radial_psd_l1_full']:>8.4f} {metrics['mean_abs_diff']:>8.4f} {roof_str:>8}",
            flush=True,
        )

    args.report_dir.mkdir(parents=True, exist_ok=True)
    comparison_path = args.report_dir / "calibration_comparison.png"
    save_calibration_comparison(comparison_path, modern_eval, list(eval_tensors.values()), real_eval, max_samples=6)
    diag_path = _maybe_save_diagnostic_plots(args.report_dir, params, eval_tensors, real_eval, args.downscale_factor)

    report = {
        "catalog": str(args.catalog),
        "samples_total": len(used_ids),
        "samples_fit": n_fit,
        "samples_eval": n_eval,
        "scene_ids": used_ids,
        "fitted_params": asdict(params),
        "optimization": history,
        "eval_comparison": eval_metrics,
        "comparison_columns": ["modern_rgb"] + list(eval_tensors.keys()) + ["real_1946"],
        "output_recipe": str(args.output_recipe),
    }
    report_path = args.report_dir / "calibration_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved calibrated recipe: {args.output_recipe}")
    print(f"Saved report:            {report_path}")
    print(f"Saved visual grid:       {comparison_path} (columns: {report['comparison_columns']})")
    if diag_path:
        print(f"Saved diagnostic plots:  {diag_path}")


if __name__ == "__main__":
    main()
