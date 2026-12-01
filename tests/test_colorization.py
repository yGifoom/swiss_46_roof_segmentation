import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from roof_segmentation.colorization import (
    ColorizationAdapter,
    ColorizationLoss,
    GANLoss,
    build_colorizer,
    build_discriminator,
    denormalize_lab,
    denormalize_with_transforms,
    lab_to_srgb,
    normalize_lab,
    run_colorization_epoch,
    srgb_to_lab,
)
from roof_segmentation.datasets import build_dataset
from roof_segmentation.datasets.transforms import Normalize

torch.set_num_threads(1)
REPO_ROOT = Path(__file__).resolve().parent.parent


def test_srgb_lab_roundtrip_and_gradients():
    torch.manual_seed(0)
    rgb = torch.rand(2, 3, 16, 16, requires_grad=True)
    lab = srgb_to_lab(rgb)
    recovered = lab_to_srgb(lab)
    assert torch.allclose(recovered, rgb, atol=1e-4)
    # Normalization roundtrip on neutral grays & colors
    lab_norm = normalize_lab(lab)
    assert lab_norm.min() >= -1.01 and lab_norm.max() <= 1.01
    recovered_norm = lab_to_srgb(denormalize_lab(lab_norm))
    assert torch.allclose(recovered_norm, rgb, atol=1e-3)
    recovered.square().mean().backward()
    assert rgb.grad is not None and torch.isfinite(rgb.grad).all()


def test_denormalize_handles_viewer_and_normalized_recipes():
    unit = torch.rand(2, 3, 8, 8)
    assert torch.allclose(denormalize_with_transforms(unit, []), unit)
    norm = Normalize([0.5], [0.5])
    signed, _ = norm(unit[0], torch.ones(1, 8, 8, dtype=torch.bool), None)
    assert torch.allclose(denormalize_with_transforms(signed[None], [norm]), unit[:1], atol=1e-6)


@pytest.mark.parametrize("in_channels,out_channels", [(1, 2), (1, 3), (3, 3)])
@pytest.mark.parametrize("norm", ["batch", "instance", "group"])
def test_unet_colorizer_shapes_and_gradients(in_channels, out_channels, norm):
    model = build_colorizer("unet_color", in_channels=in_channels, out_channels=out_channels, width=8, depth=3, norm=norm)
    x = torch.randn(2, in_channels, 19, 23)
    out = model(x)
    assert out.shape == (2, out_channels, 19, 23)
    assert out.min() >= -1.0 and out.max() <= 1.0
    out.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("spectral_norm", [False, True])
@pytest.mark.parametrize("mode", ["lsgan", "bce", "hinge"])
def test_patchgan_discriminator_and_gan_losses(spectral_norm, mode):
    disc = build_discriminator("patchgan", in_channels=3, width=8, layers=2, spectral_norm=spectral_norm)
    cond = torch.randn(2, 1, 32, 32)
    real = torch.randn(2, 2, 32, 32)
    fake = torch.randn(2, 2, 32, 32, requires_grad=True)
    gan = GANLoss(mode=mode)
    d_loss = gan.discriminator_loss(disc(cond, real), disc(cond, fake.detach()))
    g_loss = gan.generator_loss(disc(cond, fake))
    assert torch.isfinite(d_loss) and torch.isfinite(g_loss)
    g_loss.backward()
    assert fake.grad is not None and torch.isfinite(fake.grad).all()


def test_resnet_unet_colorizer_or_clear_import_error():
    if importlib.util.find_spec("torchvision") is None:
        with pytest.raises(ImportError, match="torchvision"):
            build_colorizer("resnet_unet", pretrained=False)
        return
    model = build_colorizer("resnet_unet", in_channels=1, out_channels=2, backbone="resnet18", pretrained=False)
    x = torch.randn(2, 1, 32, 32)
    out = model(x)
    assert out.shape == (2, 2, 32, 32)
    out.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_masked_losses_ignore_invalid_pixels():
    criterion = ColorizationLoss(l1_weight=5.0, ssim_weight=1.0, perceptual_weight=0.0)
    pred_space = torch.zeros(1, 2, 8, 8, requires_grad=True)
    target_space = torch.zeros(1, 2, 8, 8)
    pred_rgb = torch.full((1, 3, 8, 8), 0.5, requires_grad=True)
    target_rgb = torch.full((1, 3, 8, 8), 0.5)
    valid = torch.ones(1, 1, 8, 8, dtype=torch.bool)
    valid[:, :, :2, :] = False
    target_space[:, :, :2, :] = 999.0
    target_rgb[:, :, :2, :] = 0.0
    loss, comps = criterion(pred_space, target_space, pred_rgb, target_rgb, valid)
    assert comps["l1"] == pytest.approx(0.0, abs=1e-6)
    assert comps["ssim_loss"] == pytest.approx(0.0, abs=1e-5)
    loss.backward()
    assert torch.isfinite(pred_space.grad).all() and torch.isfinite(pred_rgb.grad).all()


@pytest.mark.parametrize("color_space,predict_lum,use_gan", [
    ("lab", False, False),
    ("lab", True, True),
    ("rgb", True, True),
])
def test_run_colorization_epoch_updates_weights_and_writes_preview(tmp_path, color_space, predict_lum, use_gan):
    adapter = ColorizationAdapter(color_space=color_space, predict_luminance=predict_lum, in_channels=1)
    gen = build_colorizer("unet_color", in_channels=adapter.in_channels, out_channels=adapter.out_channels, width=8, depth=2)
    opt_g = torch.optim.AdamW(gen.parameters(), lr=1e-2)
    disc = build_discriminator("patchgan", in_channels=adapter.discriminator_in_channels, width=8, layers=2) if use_gan else None
    opt_d = torch.optim.AdamW(disc.parameters(), lr=1e-2) if use_gan else None
    gan_loss = GANLoss("lsgan") if use_gan else None
    criterion = ColorizationLoss(l1_weight=10.0, ssim_weight=1.0)

    torch.manual_seed(1)
    target = torch.rand(2, 3, 16, 16)
    inp = target.mean(dim=1, keepdim=True)
    valid = torch.ones(2, 1, 16, 16, dtype=torch.bool)
    valid[0, :, :2, :] = False
    # Include a wholly invalid sample to verify it is safely skipped.
    invalid_batch = {"input": torch.full((1, 1, 16, 16), float("nan")), "target": torch.zeros(1, 3, 16, 16),
                     "valid": torch.zeros(1, 1, 16, 16, dtype=torch.bool)}
    valid_batch = {"input": inp, "target": target, "valid": valid}

    before_g = gen.head.weight.detach().clone()
    before_d = disc.net[-1].weight.detach().clone() if disc is not None else None
    preview = tmp_path / "preview.png"
    metrics = run_colorization_epoch(
        gen, [invalid_batch, valid_batch], torch.device("cpu"), adapter, criterion,
        opt_g=opt_g, discriminator=disc, opt_d=opt_d, gan_loss=gan_loss, gan_weight=0.5 if use_gan else 0.0,
        preview_path=preview, preview_samples=2,
    )
    assert not torch.equal(before_g, gen.head.weight)
    if disc is not None:
        assert not torch.equal(before_d, disc.net[-1].weight)
    assert preview.is_file()
    assert metrics["pixels"] == int(valid.sum().item())
    assert np.isfinite(metrics["psnr"]) and np.isfinite(metrics["ssim"]) and metrics["ab_mae"] >= 0


@pytest.fixture
def synthetic_color_catalog(tmp_path):
    scenes = []
    for idx, (name, split) in enumerate((("s1", "train"), ("s2", "train"), ("s3", "val"), ("s4", "test"))):
        y, x = np.mgrid[:32, :32]
        rgb = np.stack(((x * 7 + idx * 20) % 256, (y * 7) % 256, ((x + y) * 4) % 256), axis=-1).astype(np.uint8)
        gray = np.round(0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.uint8)
        mask = np.zeros((32, 32), dtype=np.uint8)
        mask[8:24, 8:24] = 1
        valid = np.ones((32, 32), dtype=np.uint8)
        Image.fromarray(rgb).save(tmp_path / f"{name}_modern.png")
        Image.fromarray(gray).save(tmp_path / f"{name}_1946.png")
        Image.fromarray(mask).save(tmp_path / f"{name}_mask.png")
        Image.fromarray(valid).save(tmp_path / f"{name}_valid.png")
        bounds = [2538000.0 + idx * 100, 1152000.0, 2538032.0 + idx * 100, 1152032.0]
        scenes.append({
            "id": name,
            "split": split,
            "group": name,
            "aligned": True,
            "images": {
                "modern": {"path": f"{name}_modern.png", "bounds": bounds, "crs": "EPSG:2056"},
                "1946": {"path": f"{name}_1946.png", "bounds": bounds, "crs": "EPSG:2056"},
            },
            "masks": {
                "manual_1946": {"path": f"{name}_mask.png", "validity": f"{name}_valid.png", "reference": "1946", "bounds": bounds, "crs": "EPSG:2056"},
            },
        })
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps({"scenes": scenes}))
    return catalog_path


def test_cli_train_resume_and_colorize_catalog(tmp_path, synthetic_color_catalog):
    dataset_recipe = {
        "catalog": str(synthetic_color_catalog),
        "task": "colorization",
        "input_source": "modern",
        "pairing": "self",
        "size": 32,
        "shared_transforms": [{"name": "flip"}],
        "input_transforms": [
            {"name": "grayscale"},
            {"name": "gaussian_noise", "std": 0.01},
            {"name": "normalize", "mean": [0.5], "std": [0.5]},
        ],
        "target_transforms": [{"name": "normalize", "mean": [0.5], "std": [0.5]}],
    }
    recipe_path = tmp_path / "dataset_color.json"
    recipe_path.write_text(json.dumps(dataset_recipe))

    train_cfg = {
        "dataset": str(recipe_path),
        "output": str(tmp_path / "run"),
        "seed": 7,
        "device": "cpu",
        "amp": False,
        "epochs": 1,
        "batch_size": 2,
        "workers": 0,
        "color_space": "lab",
        "predict_luminance": False,
        "in_channels": 1,
        "best_metric": "psnr",
        "preview_every": 1,
        "preview_samples": 1,
        "model": {"name": "unet_color", "kwargs": {"width": 8, "depth": 2}},
        "loss": {"l1_weight": 10.0, "ssim_weight": 1.0, "perceptual_weight": 0.0},
        "gan": {"weight": 0.2, "mode": "lsgan", "start_epoch": 2, "discriminator": {"name": "patchgan", "kwargs": {"width": 8, "layers": 2}}},
        "optimizer": {"lr": 0.001, "betas": [0.5, 0.999]},
        "scheduler": {"name": "cosine"},
    }
    cfg_path = tmp_path / "train_cfg.json"
    cfg_path.write_text(json.dumps(train_cfg))

    # 1. Dry run writes nothing
    dry = subprocess.run(
        [sys.executable, str(REPO_ROOT / "train_colorization.py"), "--config", str(cfg_path), "--dry-run"],
        capture_output=True, text=True, check=True,
    )
    assert "Dry run OK" in dry.stdout
    assert not (tmp_path / "run").exists()

    # 2. Epoch 1 training (warmup without GAN)
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "train_colorization.py"), "--config", str(cfg_path)],
        capture_output=True, text=True, check=True,
    )
    run_dir = tmp_path / "run"
    assert (run_dir / "best.pt").is_file() and (run_dir / "last.pt").is_file()
    assert (run_dir / "previews" / "val_epoch_0001.png").is_file()

    # 3. Resume to epoch 2 (GAN activates on epoch 2)
    train_cfg["epochs"] = 2
    cfg_path.write_text(json.dumps(train_cfg))
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "train_colorization.py"), "--config", str(cfg_path), "--resume", str(run_dir / "last.pt")],
        capture_output=True, text=True, check=True,
    )
    lines = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    assert len(lines) == 2 and lines[0]["gan_active"] is False and lines[1]["gan_active"] is True

    # 4. Single-image scale-matched tiled inference (2x scale -> 64x64, tiled at 32x32) + comparison image
    single_out = tmp_path / "single_rgb.png"
    subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "colorize.py"),
            "--checkpoint", str(run_dir / "best.pt"),
            "--input", str(tmp_path / "s4_1946.png"),
            "--output", str(single_out),
            "--tile-size", "32", "--overlap", "8", "--input-scale", "2.0",
            "--gamma", "1.4", "--target-mean", "0.45", "--target-std", "0.18",
            "--save-comparison", "--device", "cpu",
        ],
        capture_output=True, text=True, check=True,
    )
    assert single_out.is_file() and (tmp_path / "single_rgb_compare.png").is_file()
    with Image.open(single_out) as img:
        assert img.size == (64, 64) and img.mode == "RGB"

    # 4b. Recursive nested tiles directory (like download_tiles.py) preserves unique col_row names
    nested = tmp_path / "nested_tiles"
    (nested / "460").mkdir(parents=True)
    (nested / "461").mkdir(parents=True)
    Image.open(tmp_path / "s4_1946.png").save(nested / "460" / "769.jpeg")
    Image.open(tmp_path / "s4_1946.png").save(nested / "461" / "769.jpeg")
    nested_out = tmp_path / "nested_out"
    subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "colorize.py"),
            "--checkpoint", str(run_dir / "best.pt"),
            "--input", str(nested),
            "--output", str(nested_out),
            "--recursive", "--input-scale", "2.0", "--match-input-size", "--device", "cpu",
        ],
        capture_output=True, text=True, check=True,
    )
    assert (nested_out / "460_769.png").is_file() and (nested_out / "461_769.png").is_file()
    with Image.open(nested_out / "460_769.png") as img:
        assert img.size == (32, 32) and img.mode == "RGB"

    # 5. Catalog inference -> downstream segmentation dataset loads colorized 1946 directly!
    out_dir = tmp_path / "colorized_catalog_imgs"
    out_cat = tmp_path / "catalog_colorized.json"
    subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "colorize.py"),
            "--checkpoint", str(run_dir / "best.pt"),
            "--catalog", str(synthetic_color_catalog),
            "--source", "1946",
            "--output", str(out_dir),
            "--output-catalog", str(out_cat),
            "--device", "cpu",
        ],
        capture_output=True, text=True, check=True,
    )
    assert out_cat.is_file()
    seg_ds = build_dataset({
        "catalog": str(out_cat),
        "task": "segmentation",
        "input_source": "1946_colorized",
        "mask_sources": ["manual_1946"],
        "allow_cross_year_masks": True,
        "size": 32,
        "encoding": "binary",
    }, split="test")
    assert len(seg_ds) == 1
    assert seg_ds[0]["input"].shape == (3, 32, 32)
    assert seg_ds[0]["mask"].shape == (1, 32, 32)


def test_native_jsonl_v3_manifest_without_validity_path(tmp_path, monkeypatch):
    rgb = np.full((16, 16, 3), 120, dtype=np.uint8)
    label = np.zeros((16, 16), dtype=np.uint8)
    label[2:6, 2:6] = 2
    label[0, 0] = 255
    Image.fromarray(rgb).save(tmp_path / "img.jpg")
    Image.fromarray(label).save(tmp_path / "lbl.png")
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps({
        "basename": "crop_v3",
        "split": "train",
        "crs": "EPSG:2056",
        "bounds_lv95": [2623142.2, 1265705.6, 2623219.0, 1265782.4],
        "width": 16,
        "height": 16,
        "image_path": "img.jpg",
        "label_path": "lbl.png",
        "training_ignored_pixels": 1,
        "supervision_policy": "roof_supervision_v3_edges",
    }) + "\n")
    # Colorization indexing must not open JPEG files on disk when width/height are in manifest.
    real_open = Image.open
    opened = []
    def tracked_open(fp, *args, **kwargs):
        opened.append(Path(fp).name)
        return real_open(fp, *args, **kwargs)
    monkeypatch.setattr(Image, "open", tracked_open)
    color_ds = build_dataset({
        "catalog": str(manifest),
        "task": "colorization",
        "input_source": "modern",
        "pairing": "self",
        "size": 16,
        "input_transforms": [{"name": "grayscale"}],
    }, split="train")
    assert opened == []
    monkeypatch.setattr(Image, "open", real_open)
    assert len(color_ds) == 1
    assert color_ds[0]["input"].shape == (1, 16, 16)
    seg_ds = build_dataset({
        "catalog": str(manifest),
        "task": "segmentation",
        "input_source": "modern",
        "mask_sources": ["automatic"],
        "size": 16,
        "encoding": "binary",
        "label_maps": {"automatic": {"0": 0, "1": 1, "2": 1}},
    }, split="train")
    assert int(seg_ds[0]["valid"].sum()) == 16 * 16 - 1

