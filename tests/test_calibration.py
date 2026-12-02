import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from roof_segmentation.colorization import (
    apply_recipe_transforms,
    evaluate_alignment,
    fit_1946_degradation,
)
from roof_segmentation.datasets import build_dataset
from roof_segmentation.datasets.transforms import build_transforms

torch.set_num_threads(1)
REPO_ROOT = Path(__file__).resolve().parent.parent


def test_film_grayscale_channel_jitter_and_gaussian_blur():
    # Pure red vs pure green patch: orthochromatic weights (0.05, 0.55, 0.40) make red much darker than green.
    rgb = torch.zeros(3, 16, 16)
    rgb[0, :, :8] = 1.0  # red roof half
    rgb[1, :, 8:] = 1.0  # green grass half
    valid = torch.ones(1, 16, 16, dtype=torch.bool)
    gen = torch.Generator().manual_seed(0)

    film = build_transforms([{"name": "film_grayscale", "weights": [0.05, 0.55, 0.40]}], training=False)[0]
    gray, v = film(rgb, valid, gen)
    assert v is valid and gray.shape == (1, 16, 16)
    assert gray[0, 0, 0].item() == pytest.approx(0.05, abs=1e-5)
    assert gray[0, 0, 12].item() == pytest.approx(0.55, abs=1e-5)

    # channel_jitter is train-only by default
    assert len(build_transforms([{"name": "channel_jitter", "amount": 0.2}], training=False)) == 0
    jitter = build_transforms([{"name": "channel_jitter", "amount": 0.2}], training=True)[0]
    mid_rgb = torch.full((3, 16, 16), 0.5)
    jittered, _ = jitter(mid_rgb, valid, gen)
    assert jittered.min() >= 0.0 and jittered.max() <= 1.0 and not torch.equal(jittered, mid_rgb)

    # gaussian_blur smooths step edge while keeping values in [0, 1]
    blur = build_transforms([{"name": "gaussian_blur", "sigma": 1.2}], training=False)[0]
    blurred, _ = blur(gray, valid, gen)
    assert blurred.shape == gray.shape and blurred.min() >= 0.0 and blurred.max() <= 1.0
    assert blurred[0, 8, 7].item() > gray[0, 8, 7].item()  # edge diffused across boundary


def test_bad_new_transform_parameters_rejected():
    for spec in (
        {"name": "film_grayscale", "weights": [0, 0, 0]},
        {"name": "film_grayscale", "weights": [-0.1, 0.6, 0.5]},
        {"name": "channel_jitter", "amount": 1.2},
        {"name": "gaussian_blur", "sigma": -0.5},
    ):
        with pytest.raises(ValueError):
            build_transforms([spec])


def _synthetic_scene_batch(n: int, size: int = 64, seed: int = 123) -> torch.Tensor:
    """Create colorful synthetic aerial scenes (red roofs, green fields, blue/gray roads)."""
    rng = np.random.default_rng(seed)
    imgs = []
    yy, xx = np.mgrid[:size, :size].astype(np.float32) / size
    for _ in range(n):
        # Smooth multi-frequency background fields
        r = 0.25 + 0.20 * np.sin(2 * np.pi * (xx * rng.uniform(1, 3) + rng.uniform()))
        g = 0.45 + 0.25 * np.cos(2 * np.pi * (yy * rng.uniform(1, 3) + rng.uniform()))
        b = 0.25 + 0.15 * np.sin(2 * np.pi * ((xx + yy) * rng.uniform(1, 3)))
        img = np.stack((r, g, b), axis=0)
        # Add bright red terracotta roofs and neutral white/gray roads
        for _ in range(4):
            y0, x0 = int(rng.integers(4, size - 16)), int(rng.integers(4, size - 16))
            h, w = int(rng.integers(8, 16)), int(rng.integers(8, 16))
            img[:, y0:y0 + h, x0:x0 + w] = np.array([0.82, 0.28, 0.16])[:, None, None]
        road_y = int(rng.integers(4, size - 8))
        img[:, road_y:road_y + 4, :] = 0.72
        imgs.append(np.clip(img, 0.0, 1.0))
    return torch.from_numpy(np.stack(imgs, axis=0)).float()


def test_fit_recovers_orthochromatic_film_with_outliers():
    modern = _synthetic_scene_batch(12, size=64, seed=7)
    gt_specs = [
        {"name": "film_grayscale", "weights": [0.08, 0.52, 0.40]},
        {"name": "downscale", "factor": 2, "restore_size": False, "mode": "area"},
        {"name": "gaussian_blur", "sigma": 0.9},
        {"name": "gamma", "gamma": 0.78},
        {"name": "gain", "factor": 0.95, "offset": 0.08},
        {"name": "gaussian_noise", "std": 0.025, "train_only": False},
        {"name": "resize", "size": 64},
    ]
    real_1946 = apply_recipe_transforms(modern, gt_specs, seed=99, training=False)

    # Inject 12% strong building-change outliers on training pairs to test robustness.
    noisy_targets = real_1946[:8].clone()
    noisy_targets[:, :, :8, :32] = 0.95  # fake newly built bright block (~12.5% area)

    params, history = fit_1946_degradation(
        modern[:8], noisy_targets,
        downscale_factor=2, steps=260, lr=0.05, keep_fraction=0.70,
    )
    assert history["final_loss"] < history["initial_loss"]
    # Red channel weight must drop strongly below Rec.601 (0.299) toward orthochromatic 0.08.
    assert params.weights[0] < 0.16
    assert abs(params.weights[0] - 0.08) < 0.08
    assert abs(params.gamma - 0.78) < 0.25
    assert abs(params.offset - 0.08) < 0.10
    assert 0.005 < params.noise_std < 0.06

    # Evaluate on held-out pairs (last 4): calibrated recipe must clearly beat Rec.601 baseline.
    rec601 = apply_recipe_transforms(modern[8:], [{"name": "grayscale"}], seed=1, training=False)
    calib = apply_recipe_transforms(
        modern[8:], params.to_input_transforms(size=64, channel_jitter=0, color_jitter_brightness=0, color_jitter_contrast=0),
        seed=1, training=False,
    )
    m_base = evaluate_alignment(rec601, real_1946[8:], downscale_factor=2)
    m_cal = evaluate_alignment(calib, real_1946[8:], downscale_factor=2)
    assert m_cal["wasserstein_1"] < m_base["wasserstein_1"] * 0.5
    assert m_cal["trimmed_l1"] < m_base["trimmed_l1"] * 0.5
    assert m_cal["radial_psd_l1_full"] < m_base["radial_psd_l1_full"]


def test_calibrate_cli_exports_valid_recipe_and_report(tmp_path):
    modern = _synthetic_scene_batch(6, size=32, seed=21)
    gt_specs = [
        {"name": "film_grayscale", "weights": [0.10, 0.55, 0.35]},
        {"name": "downscale", "factor": 2, "restore_size": False, "mode": "area"},
        {"name": "gamma", "gamma": 0.80},
        {"name": "gain", "factor": 1.0, "offset": 0.05},
        {"name": "gaussian_noise", "std": 0.02, "train_only": False},
        {"name": "resize", "size": 32},
    ]
    real = apply_recipe_transforms(modern, gt_specs, seed=5, training=False)
    scenes = []
    for i in range(6):
        m_arr = (modern[i].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        r_arr = (real[i, 0].numpy() * 255).round().astype(np.uint8)
        lbl = np.zeros((32, 32), dtype=np.uint8)
        lbl[8:20, 8:20] = 2
        Image.fromarray(m_arr).save(tmp_path / f"s{i}_modern.png")
        Image.fromarray(r_arr).save(tmp_path / f"s{i}_1946.png")
        Image.fromarray(lbl).save(tmp_path / f"s{i}_lbl.png")
        scenes.append({
            "id": f"s{i}",
            "split": "train",
            "aligned": True,
            "images": {"modern": f"s{i}_modern.png", "1946": f"s{i}_1946.png"},
            "masks": {"automatic": {"path": f"s{i}_lbl.png", "reference": "modern"}},
        })
    cat_path = tmp_path / "catalog.json"
    cat_path.write_text(json.dumps({"scenes": scenes}))

    out_recipe = tmp_path / "calibrated.json"
    report_dir = tmp_path / "report"
    subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "calibrate_1946_recipe.py"),
            "--catalog", str(cat_path),
            "--samples", "6",
            "--size", "32",
            "--downscale-factor", "2",
            "--steps", "80",
            "--output-recipe", str(out_recipe),
            "--report-dir", str(report_dir),
            "--offline",
        ],
        capture_output=True, text=True, check=True,
    )
    assert out_recipe.is_file()
    assert (report_dir / "calibration_report.json").is_file()
    assert (report_dir / "calibration_comparison.png").is_file()

    # Exported recipe must load directly into build_dataset() for colorization training.
    ds = build_dataset(out_recipe, split="train")
    sample = ds[0]
    assert sample["input"].shape == (1, 32, 32)
    assert sample["target"].shape == (3, 32, 32)
