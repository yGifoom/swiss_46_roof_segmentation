import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from roof_segmentation.colorization import (
    AdaptationModules,
    ColorizationAdapter,
    ColorizationLoss,
    GANLoss,
    Real1946PatchDataset,
    build_colorizer,
    build_discriminator,
    run_hybrid_colorization_epoch,
    save_real1946_preview,
    structure_consistency_loss,
)
from roof_segmentation.datasets import DatasetConfig
from roof_segmentation.datasets.transforms import build_transforms

torch.set_num_threads(1)
REPO_ROOT = Path(__file__).resolve().parent.parent


def test_domain_randomization_transforms_and_recipe():
    cfg = DatasetConfig(**json.loads((REPO_ROOT / "configs/datasets/colorization_1946_domain_rand.json").read_text()))
    x = torch.rand(3, 256, 256)
    v = torch.ones(1, 256, 256, dtype=torch.bool)

    for training in (True, False):
        pipe = build_transforms(cfg.input_transforms, shared=False, training=training)
        g1 = torch.Generator().manual_seed(123)
        g2 = torch.Generator().manual_seed(123)
        y1, v1 = x.clone(), v.clone()
        y2, v2 = x.clone(), v.clone()
        for t in pipe:
            y1, v1 = t(y1, v1, g1)
            y2, v2 = t(y2, v2, g2)
        assert y1.shape == (1, 256, 256) and v1.shape == (1, 256, 256)
        assert y1.min() >= 0.0 and y1.max() <= 1.0
        assert torch.equal(y1, y2)  # Strictly deterministic given generator seed.


def test_jpeg_and_domain_rand_validation():
    img = torch.linspace(0, 1, 16 * 16).view(1, 16, 16)
    valid = torch.ones(1, 16, 16, dtype=torch.bool)
    gen = torch.Generator().manual_seed(0)
    jpeg = build_transforms([{"name": "jpeg_compression", "quality": 25}], training=False)[0]
    out, v = jpeg(img, valid, gen)
    assert v is valid and out.shape == img.shape and out.min() >= 0.0 and out.max() <= 1.0
    assert not torch.equal(out, img)

    for bad in (
        {"name": "jpeg_compression", "quality": 3},
        {"name": "random_jpeg", "min_quality": 80, "max_quality": 40},
        {"name": "random_blur", "min_sigma": 2.0, "max_sigma": 1.0},
        {"name": "random_tone", "gamma_range": [2.0, 1.0]},
        {"name": "random_noise", "min_std": 0.1, "max_std": 0.01},
    ):
        with pytest.raises(ValueError):
            build_transforms([bad])


def test_structure_consistency_loss_is_tone_invariant_and_edge_sensitive():
    yy, xx = torch.meshgrid(torch.linspace(0, 1, 32), torch.linspace(0, 1, 32), indexing="ij")
    base = ((xx > 0.4) & (yy > 0.3) & (xx < 0.75) & (yy < 0.7)).float()[None, None]
    # Same roof shifted in brightness/contrast (simulating haze removal) -> nearly zero structural loss
    dehazed_rgb = (base * 0.5 + 0.35).expand(1, 3, 32, 32)
    hazy_gray = (base * 0.25 + 0.55)
    loss_aligned = structure_consistency_loss(dehazed_rgb, hazy_gray).item()

    # Shifted/hallucinated roof -> large structural loss
    shifted_rgb = torch.roll(dehazed_rgb, shifts=6, dims=-1)
    loss_shifted = structure_consistency_loss(shifted_rgb, hazy_gray).item()
    assert loss_aligned < 0.02
    assert loss_shifted > loss_aligned + 0.15


def test_real_1946_patch_dataset_skips_comparisons_and_blanks(tmp_path):
    (tmp_path / "tiles" / "460").mkdir(parents=True)
    (tmp_path / "comparisons").mkdir(parents=True)
    yy, xx = np.mgrid[:32, :32]
    textured = ((xx * 7 + yy * 5) % 256).astype(np.uint8)
    blank = np.full((32, 32), 240, dtype=np.uint8)
    Image.fromarray(textured).save(tmp_path / "tiles" / "460" / "769.jpeg")
    Image.fromarray(blank).save(tmp_path / "tiles" / "460" / "770.jpeg")
    Image.fromarray(textured).save(tmp_path / "comparisons" / "769_compare.png")

    ds = Real1946PatchDataset(tmp_path, crop_size=32, input_scale=2.0, crops_per_tile=2, training=True, seed=7)
    assert len(ds.paths) == 2  # comparisons/ ignored
    assert len(ds) == 4
    sample = ds[1]  # index 1 hits blank tile -> should retry onto textured tile
    assert sample["input"].shape == (1, 32, 32)
    assert sample["input"].std().item() > 0.01


def test_hybrid_cyclegan_epoch_updates_all_networks(tmp_path):
    adapter = ColorizationAdapter(color_space="lab", predict_luminance=True, in_channels=1)
    gen = build_colorizer("unet_color", in_channels=1, out_channels=3, width=8, depth=2)
    rev = build_colorizer("unet_color", in_channels=3, out_channels=1, width=8, depth=2, norm="instance")
    d_pair = build_discriminator("patchgan", in_channels=4, width=8, layers=2)
    d_rgb = build_discriminator("patchgan", in_channels=3, width=8, layers=2, spectral_norm=True)
    d_46 = build_discriminator("patchgan", in_channels=1, width=8, layers=2, spectral_norm=True)

    opt_g = torch.optim.AdamW(gen.parameters(), lr=1e-2)
    opt_d = torch.optim.AdamW(d_pair.parameters(), lr=1e-2)
    adapt = AdaptationModules(
        reverse_gen=rev,
        disc_rgb=d_rgb,
        disc_1946=d_46,
        opt_f=torch.optim.AdamW(rev.parameters(), lr=1e-2),
        opt_d_rgb=torch.optim.AdamW(d_rgb.parameters(), lr=1e-2),
        opt_d_1946=torch.optim.AdamW(d_46.parameters(), lr=1e-2),
        gan_loss=GANLoss("lsgan"),
    )
    criterion = ColorizationLoss(l1_weight=10.0, ssim_weight=1.0)

    torch.manual_seed(0)
    paired_batch = {
        "input": torch.rand(2, 1, 32, 32),
        "target": torch.rand(2, 3, 32, 32),
        "valid": torch.ones(2, 1, 32, 32, dtype=torch.bool),
    }
    real_batch = {"input": torch.rand(2, 1, 32, 32), "valid": torch.ones(2, 1, 32, 32, dtype=torch.bool)}

    before = {
        "g": gen.head.weight.detach().clone(),
        "f": rev.head.weight.detach().clone(),
        "d_rgb": d_rgb.net[-1].weight.detach().clone(),
        "d_46": d_46.net[-1].weight.detach().clone(),
    }
    metrics = run_hybrid_colorization_epoch(
        gen, [paired_batch], [real_batch], torch.device("cpu"), adapter, criterion, opt_g, adapt,
        adapt_g_active=True, discriminator=d_pair, opt_d=opt_d, gan_loss=GANLoss("lsgan"), gan_weight=0.25,
    )
    assert not torch.equal(before["g"], gen.head.weight)
    assert not torch.equal(before["f"], rev.head.weight)
    assert not torch.equal(before["d_rgb"], d_rgb.net[-1].weight)
    assert not torch.equal(before["d_46"], d_46.net[-1].weight)
    assert np.isfinite(metrics["loss_cyc_real"]) and np.isfinite(metrics["loss_cyc_modern"])

    preview_path = tmp_path / "real_preview.png"
    stats = save_real1946_preview(preview_path, gen, rev, [real_batch], torch.device("cpu"), adapter, max_samples=2)
    assert preview_path.is_file()
    assert stats["real1946_cycle_l1"] >= 0.0


def test_cli_domain_rand_init_and_real1946_adapt_resume(tmp_path):
    # Create tiny synthetic paired modern catalog + unlabeled real 1946 tile directory.
    scenes = []
    for idx, (name, split) in enumerate((("t1", "train"), ("t2", "train"), ("v1", "val"))):
        yy, xx = np.mgrid[:32, :32]
        rgb = np.stack(((xx * 7 + idx * 30) % 256, (yy * 7) % 256, ((xx + yy) * 4) % 256), axis=-1).astype(np.uint8)
        Image.fromarray(rgb).save(tmp_path / f"{name}.png")
        scenes.append({"id": name, "split": split, "aligned": True, "images": {"modern": f"{name}.png"}})
    cat_path = tmp_path / "catalog.json"
    cat_path.write_text(json.dumps({"scenes": scenes}))

    real_dir = tmp_path / "real_1946" / "tiles"
    real_dir.mkdir(parents=True)
    for i in range(2):
        yy, xx = np.mgrid[:32, :32]
        gray = ((xx * 5 + yy * 3 + i * 40) % 256).astype(np.uint8)
        Image.fromarray(gray).save(real_dir / f"r{i}.jpeg")

    recipe = {
        "catalog": str(cat_path),
        "task": "colorization",
        "input_source": "modern",
        "pairing": "self",
        "size": [32, 32],
        "input_transforms": [
            {"name": "channel_jitter", "amount": 0.2, "train_only": False},
            {"name": "film_grayscale", "weights": [0.06, 0.23, 0.71]},
            {"name": "downscale", "factor": 2, "restore_size": False, "mode": "area"},
            {"name": "random_blur", "min_sigma": 0.2, "max_sigma": 0.8, "train_only": False},
            {"name": "random_tone", "gamma_range": [0.7, 1.1], "gain_range": [0.7, 1.1], "offset_range": [0.0, 0.2], "train_only": False},
            {"name": "random_noise", "min_std": 0.01, "max_std": 0.03, "train_only": False},
            {"name": "random_jpeg", "min_quality": 45, "max_quality": 85, "train_only": False},
            {"name": "resize", "size": 32},
        ],
    }
    recipe_path = tmp_path / "recipe.json"
    recipe_path.write_text(json.dumps(recipe))

    # Stage 1: train 1 epoch of domain-randomized paired model
    cfg1 = {
        "dataset": str(recipe_path),
        "output": str(tmp_path / "run_dr"),
        "seed": 11,
        "device": "cpu",
        "amp": False,
        "epochs": 1,
        "batch_size": 2,
        "workers": 0,
        "color_space": "lab",
        "predict_luminance": True,
        "in_channels": 1,
        "model": {"name": "unet_color", "kwargs": {"width": 8, "depth": 2}},
        "loss": {"l1_weight": 10.0, "ssim_weight": 1.0},
        "gan": {"weight": 0.0},
        "optimizer": {"lr": 0.001},
    }
    cfg1_path = tmp_path / "cfg1.json"
    cfg1_path.write_text(json.dumps(cfg1))
    subprocess.run([sys.executable, str(REPO_ROOT / "train_colorization.py"), "--config", str(cfg1_path)],
                   capture_output=True, text=True, check=True)
    base_ckpt = tmp_path / "run_dr" / "best.pt"
    assert base_ckpt.is_file()

    # Stage 2: warm-start from base_ckpt + unpaired real-1946 CycleGAN (epoch 1 warmup -> resume epoch 2 active)
    cfg2 = dict(cfg1)
    cfg2["output"] = str(tmp_path / "run_adapt")
    cfg2["real_1946"] = {
        "dir": str(real_dir),
        "input_scale": 1.5,
        "crops_per_tile": 2,
        "start_epoch": 2,
        "disc_width": 8,
        "disc_layers": 2,
        "reverse_gen": {"name": "unet_color", "kwargs": {"width": 8, "depth": 2, "norm": "instance"}},
    }
    cfg2_path = tmp_path / "cfg2.json"
    cfg2_path.write_text(json.dumps(cfg2))
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "train_colorization.py"), "--config", str(cfg2_path), "--init-generator", str(base_ckpt)],
        capture_output=True, text=True, check=True,
    )
    adapt_dir = tmp_path / "run_adapt"
    assert (adapt_dir / "previews" / "real1946_epoch_0001.png").is_file()

    # Resume to epoch 2 (full G adaptation active)
    cfg2["epochs"] = 2
    cfg2_path.write_text(json.dumps(cfg2))
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "train_colorization.py"), "--config", str(cfg2_path), "--resume", str(adapt_dir / "last.pt")],
        capture_output=True, text=True, check=True,
    )
    records = [json.loads(line) for line in (adapt_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    assert len(records) == 2 and records[0]["adapt_active"] is False and records[1]["adapt_active"] is True
    assert (adapt_dir / "previews" / "real1946_epoch_0002.png").is_file()

    # Adapted checkpoint works directly with colorize.py
    out_img = tmp_path / "adapted_out.png"
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "colorize.py"), "--checkpoint", str(adapt_dir / "best.pt"),
         "--input", str(real_dir / "r0.jpeg"), "--output", str(out_img), "--device", "cpu"],
        capture_output=True, text=True, check=True,
    )
    assert out_img.is_file()
