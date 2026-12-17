# Detailed Developer & Tooling Documentation

This document collects the lower-level reference for the modular dataset builder, swisstopo WMTS tile downloader, binary segmentation CLI (`train.py`), colorization module options, interactive browser dataset inspector (`view_dataset.py`), and SAM/GrabCut manual labeling workbench.

---

## 1. Modular dataset constructor

Use `roof_segmentation.datasets.build_dataset()` or `build_dataloader()` with a JSON recipe. Three base recipes import the `swissimage_20000` JSONL catalog and preserve its fixed train/validation/test assignments:

| Recipe in `configs/datasets/` | Input | Target |
| --- | --- | --- |
| `provided_roofs.json` | Modern RGB | Binary roof mask (`supervision_v3_edges`) |
| `provided_colorization.json` | Grayscale derived from RGB | Original RGB |
| `provided_super_resolution.json` | Degraded 64×64 RGB | Clean 256×256 RGB |
| `colorization_1946_calibrated.json` | Physics-calibrated 1946 grayscale | Clean 256×256 RGB |
| `colorization_1946_domain_rand.json` | Domain-randomized 1946 grayscale | Clean 256×256 RGB |
| `roofs_1946_domain_rand.json` | Domain-randomized 1946 (3-ch gray) | Binary roof mask |

```python
from roof_segmentation.datasets import build_dataset, build_dataloader

dataset = build_dataset("configs/datasets/provided_roofs.json", split="train")
loader = build_dataloader("configs/datasets/provided_super_resolution.json",
                          split="train", batch_size=4, workers=2)
for epoch in range(10):
    loader.dataset.set_epoch(epoch)
    for batch in loader:
        inputs, targets, valid = batch["input"], batch["target"], batch["valid"]
```

Every sample provides `input`, `target`, boolean `input_valid`/`valid`, scene and target IDs, source names, task, and a `paired` flag. Images are float CHW tensors; validity is `1HW` on the corresponding image/target grid. Binary segmentation targets are float `1HW`; `encoding="classes", num_classes=3` produces long `HW` targets. Segmentation samples also expose `image`/`mask` aliases for `train.py`.

```bash
python inspect_dataset.py --config configs/datasets/provided_super_resolution.json
python train.py --config configs/baseline.json \
  --dataset-config configs/datasets/provided_roofs.json --output runs/modern-roofs
```

### Catalog and source selection

`configs/datasets/catalog.example.json` shows how to list registered scenes with `id`, `split`, optional spatial `group`, an `images` dictionary keyed by source (`1946` and `2026`, or `modern`), and a `masks` dictionary keyed by annotation source/version. The catalog accepts JSON lists, `{"scenes": [...]}`, or JSONL.

- An asset is a path string or an object with `path` and optional `validity`, `valid_pixels`, one-based `bands`, `scale` (default 255), `reader`, and virtual `window=[col,row,width,height]`.
- Paths in a catalog resolve relative to the catalog file; recipe `"catalog"` paths resolve relative to the recipe JSON file (`configs/datasets/*.json` uses `../../data/swissimage_20000/manifest.jsonl`).
- `mask_sources=["manual_1946", "automatic"]` selects the first available source per scene. `label_maps` specifies each source's raw-to-target class mapping (`{0:0, 1:1, 2:1}` merges contour + interior into roof; `{0:0, 1:0, 2:1}` keeps interior only).
- Using a modern mask on historical imagery requires `allow_cross_year_masks=true`.

### Pairing, transforms, and validity

- `pairing="paired"` selects assets from one scene (requiring matching bounds/CRS or `aligned=true`).
- `pairing="self"` builds a clean target from the same source before input degradation.
- `pairing="unpaired"` samples target-domain images independently from the same split (`paired=false`).
- Execution order: native `patch_size`/window → common `size` → shared geometry (`flip`, `rotate90`, `random_crop`, `resize`) → independent input/target transforms (`grayscale`, `film_grayscale`, `channel_jitter`, `downscale`, `gaussian_blur`, `random_blur`, `gamma`, `gain`, `exposure`, `brightness`, `contrast`, `color_jitter`, `random_tone`, `gaussian_noise`, `random_noise`, `jpeg_compression`, `random_jpeg`, `normalize`).
- Call `set_epoch(epoch)` for epoch-varying training augmentation; randomness depends deterministically on seed, scene, patch, and epoch independently of worker count.
- Extend `AssetReader`, `ImageTransform`, or `SharedTransform` and register in `READERS`, `IMAGE_TRANSFORMS`, or `SHARED_TRANSFORMS`.

---

## 2. Downloading historical 1946 tiles (`download_tiles.py`)

`download_tiles.py` retrieves the public **SWISSIMAGE HIST 1946 WMTS layer** (`ch.swisstopo.swissimage-product_1946`) using only Python 3.10+ and its standard library (no PyTorch or ML packages needed).

Coordinates are **Swiss LV95 metres (`EPSG:2056`)** in `minX minY maxX maxY` order:

```bash
# Dry-run: inspect tile count and example URL without downloading
python download_tiles.py \
  --bbox 2598125 1197000 2602500 1200000 \
  --output data/bern-1946 --dry-run

# Download at most 20 tiles (resumable; re-run to fetch the next batch)
python download_tiles.py \
  --bbox 2598125 1197000 2602500 1200000 \
  --output data/bern-1946 --max-tiles 20
```

- Defaults to native 1 m/pixel (`256×256` JPEG tiles), 1 request/second, `--max-gb 1`, `--min-free-gb 0.5`, with exponential backoff on HTTP 429/5xx.
- Output layout: `tiles/<zoom>/<col>/<row>.jpeg`, `.jgw` world files, `.jpeg.aux.xml` GDAL sidecars, `downloads.sqlite3` resume index with SHA-256 hashes, `source.json`, `capabilities.xml`, and `manifest.json`.
- Please respect the [swisstopo FSDI operating conditions](https://www.geo.admin.ch/en/general-terms-of-use-fsdi) and keep request volume moderate.

---

## 3. Binary segmentation CLI (`train.py`), models, and losses

`train.py` trains binary segmentation baselines (`unet`, `unet_bn`, `tiny_fcn`) from either a dataset recipe (`--dataset-config`) or a GeoTIFF/shapefile manifest (`--manifest`, see `configs/labeled.example.json`):

```bash
python train.py --config configs/baseline.json \
  --dataset-config configs/datasets/provided_roofs.json \
  --loss bce_dice --output runs/unet-baseline

# Resume a previous run (increase epochs in config)
python train.py --config configs/baseline.json \
  --dataset-config configs/datasets/provided_roofs.json \
  --resume runs/unet-baseline/last.pt --output runs/unet-baseline
```

- **Adding a model:** subclass `SegmentationModel` in `roof_segmentation/models/base.py`, implement `forward(images)` returning raw logits `[B, 1, H, W]`, and register in `MODELS` inside `roof_segmentation/models/__init__.py`.
- **Losses (`roof_segmentation/losses/`):** `bce` (optional `pos_weight`), `dice` (optional `smooth`), and `bce_dice`, all masking invalid pixels automatically.

---

## 4. Colorization module (`roof_segmentation/colorization/`)

- **Generators:** `unet_color` (from-scratch U-Net) and `resnet_unet` (pretrained `torchvision` ResNet18/34/50 encoder + U-Net decoder).
- **Color spaces:** `lab` (predicts `(a, b)` or full `(L, a, b)` with `predict_luminance=true`) and `rgb`.
- **Losses:** masked `L1` / `Smooth L1`, differentiable masked `SSIM`, `VGG16` perceptual loss, conditional `PatchGAN` (`lsgan`/`bce`/`hinge`), plus hybrid unpaired CycleGAN adaptation (reverse generator `F`, physics anchor, contrast-invariant local structure loss).
- **Configs in `configs/`:**
  - `colorization_unet.json` — Run 1 from-scratch Lab `(a, b)` baseline
  - `colorization_resnet34_gan.json` — Runs 2–4 ResNet34 + PatchGAN (`L1 + SSIM + VGG + LSGAN`)
  - `colorization_resnet34_domain_rand.json` — ResNet34 + PatchGAN with domain randomization
  - `colorization_resnet34_real1946_adapt.json` — Run 5 hybrid paired + unpaired real-1946 CycleGAN adaptation
  - `colorization_pix2pix_rgb.json` — RGB Pix2Pix ablation

---

## 5. Browser dataset inspector & manual labeling workbench (`view_dataset.py`)

Launch the local web UI (CPU-only; works with or without a local catalog):

```bash
# Public swisstopo 1946/2026 WMS mode (no local dataset required)
python view_dataset.py --port 8765

# Connected to swissimage_20000 and optional SAM ViT-B checkpoint for manual labeling
python view_dataset.py --port 8765 \
  --catalog data/swissimage_20000/manifest.jsonl \
  --annotation-dir data/manual_annotations \
  --sam-checkpoint checkpoints/sam_vit_b_01ec64.pth
```

For remote machines, forward the port via SSH (`ssh -N -L 8765:127.0.0.1:8765 <user>@<remote-host>`) and open the full tokenized URL printed by the server (`http://127.0.0.1:8765/#token=...`).

- **Inspector:** synchronized 1946 / 2026 views (presets for Lausanne Cathedral, La Palud, Saint-Sulpice, Ecublens + random catalog draws), interactive transform pipeline editor with live preview, pixel grid zoom, and `DatasetConfig` JSON import/export.
- **Manual labeling window (`Label this patch`):** non-destructive annotation on untransformed imagery with SAM ViT-B click prompts (requires `requirements-labeling.txt` and `sam_vit_b_01ec64.pth`), GrabCut CPU fallback, polygon drawing/vertex editing, roof hole brush, and synchronized cross-year reference overlays. Saves immutable binary roof + validity PNGs and an updated `<annotation-dir>/catalog.json` (`manual_modern` / `manual_1946`) without ever modifying the source dataset.
