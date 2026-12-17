# When did the Buildings go? — Finding Roofs in 1946 Aerial Photographs

EPFL **CS-433 Machine Learning (ML4Science)** project in collaboration with the **Digital Humanities Laboratory (DHLAB / Time Machine Unit)**, EPFL.
**Authors:** Emma Meregalli, Matteo Burzio, Giovanni Santantonio.
**Supervisors:** Prof. Isabella Di Lenardo & Rémi Petitpierre.

This repository implements an end-to-end pipeline to detect individual building roofs in unlabeled 1946 Swiss aerial photographs (`1 m/px`, orthochromatic grayscale) and compare them against modern 2021–2025 orthophotos (`SWISSIMAGE`, `0.1 m/px`):

1. **Physics-calibrated 1946 degradation** fitted on aligned modern/1946 pairs (`calibrate_1946_recipe.py`),
2. **Historical image colorization & restoration** via ResNet34 U-Net + PatchGAN and physics-anchored CycleGAN adaptation (`train_colorization.py`, `colorize.py`),
3. **Mask2Former instance segmentation** comparing clean vs. degraded training (Models A & B: `train_mask2former.py`, `evaluate_mask2former.py`),
4. **Non-destructive SAM + swisstopo LiDAR label cleaning** (`scripts/clean_train_dataset_v2.py`) and a **multi-scale 512×512 Mask2Former with a full-resolution perimeter head** (`train_m2f.py`, `eval_m2f.py`), and
5. **1946–2026 building change analysis** on real historical scans (`scripts/compute_1946_2026_change.py`).

<p align="center">
  <img src="assets/fig_1946_challenge.png" width="760" alt="Why 1946 roof recognition is difficult compared to modern 2026 imagery" />
</p>

---

## Key Results

### Instance Segmentation — Models A & B (3,333 test tiles, 20,786 roofs, thr = 0.9)

| Model | Test photos | Pixel IoU | Precision | Recall | Instance F1 |
| --- | --- | :---: | :---: | :---: | :---: |
| **Model A** (clean 2026) | Clean 2026 | **0.772** | 0.785 | **0.620** | **0.693** |
| **Model A** (clean 2026) | 1946-like | 0.258 | 0.487 | 0.085 | 0.144 |
| **Model B** (1946 recipe) | Clean 2026 | 0.608 | **0.794** | 0.514 | 0.624 |
| **Model B** (1946 recipe) | 1946-like | **0.498** | **0.681** | **0.355** | **0.466** |

### Baselines & Final Model — Run 3 (1,000 test tiles, 512×512 merged-building masks)

| Model | 1946-like IoU | 1946-like F1 | Clean IoU | Clean F1 |
| --- | :---: | :---: | :---: | :---: |
| `UNetBN` (clean baseline) | 0.151 | 0.004 | 0.768 | 0.768 |
| `UNetBN` on Colorized Run 5 (`last.pt`) | 0.096 | 0.054 | — | — |
| Run 3 on Colorized Run 5 (`last.pt`, 300 tiles) | 0.357 | 0.328 | — | — |
| Run 1 (perimeter head, 14 ep) | 0.688 | 0.685 | **0.813** | 0.832 |
| Run 2 (+ free-form SAM, 16 ep) | 0.674 | 0.671 | 0.799 | 0.807 |
| **Run 3 (final: rigid SAM + LiDAR, 20 ep)** | **0.697** | **0.696** | 0.807 | **0.838** |

- **Real 1946 scans:** Run 3 recovers urban roofs in Lausanne (**90.4%** of detected 1946 roof area matches 2026 across 10 unseen tiles), while still over-predicting on dark rural vegetation/fields in Ecublens; Run 5 colorization (`last.pt`) lifts dark terracotta roofs and eliminates speckles on unseen 1946 scans, enabling clean-trained Model A to recover part of the roofs.

<p align="center">
  <img src="assets/fig_distribution_gap.png" width="760" alt="Distribution gap between 2026, calibrated/randomized recipes, and real 1946 scans" />
</p>
<p align="center">
  <img src="assets/fig_colorization.png" width="760" alt="Colorization progression from Run 1 to Run 5 on an unseen 1946 Lausanne tile" />
</p>
<p align="center">
  <img src="assets/fig_seg_main.png" width="760" alt="Run 3 segmentation directly on real 1946 Lausanne and Ecublens scans" />
</p>

---

## Repository structure

| Path | Purpose |
| --- | --- |
| `calibrate_1946_recipe.py` | Fits the 7-parameter 2026→1946 film degradation model on aligned pairs via swisstopo WMS |
| `train_colorization.py`, `colorize.py` | Paired Pix2Pix-style + unpaired physics-anchored CycleGAN colorizer training (Runs 1–5) and Hann-blended inference |
| `train_mask2former.py`, `evaluate_mask2former.py` | Models A (clean) & B (1946 recipe) Mask2Former instance segmentation training and evaluation |
| `sweep_thresholds.py`, `predict_1946.py`, `show_predictions.py` | Validation threshold sweep and qualitative visualization for Models A & B |
| `train_m2f.py`, `eval_m2f.py` | Final 512×512 multi-scale Mask2Former + perimeter head (1-GPU or 2-GPU DDP via `torchrun`) |
| `train.py` | Clean baseline U-Net / UNetBN binary segmentation trainer |
| `download_tiles.py` | Automatic swisstopo WMTS downloader for 1946 aerial tiles (stdlib only) |
| `view_dataset.py` | Interactive browser dataset inspector & SAM/GrabCut manual labeling workbench |
| `scripts/clean_train_dataset_v2.py` | Non-destructive Rigid-SAM + Run 1 + swisstopo LiDAR (nDSM) training label cleaner |
| `scripts/run3_ddp_gpu02.sh` | End-to-end 2-GPU DDP training + evaluation script for the final model (Run 3) |
| `scripts/compute_1946_2026_change.py` | Real 1946 vs. 2026 building persistence/demolition/new-construction analysis (auto-fetches missing WMS tiles) |
| `configs/` | Experiment configs (`colorization_*.json`, `baseline.json`) and dataset recipes (`configs/datasets/`) |
| `roof_segmentation/` | Core package (`datasets/`, `colorization/`, `mask2former_pipeline/`, `models/`, `losses/`, `viewer/`) |
| `tests/` | Automated pytest suite (195 unit tests covering datasets, calibration, colorization, CycleGAN, and Mask2Former) |
| `docs/DETAILS.md` | Lower-level reference for the dataset API, WMTS downloader, binary CLI, and labeling workbench |

---

## Installation & environment

Tested with **Python 3.12** and PyTorch 2.x (CUDA 12.6 on Linux; inference and tests also run on CPU; `download_tiles.py` and the manual labeling workbench use POSIX `fcntl` file locking on Linux/macOS). From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Optional: for SAM + LiDAR label cleaning (scripts/clean_train_dataset_v2.py)
pip install -r requirements-labeling.txt
# Optional: for running the test suite
pip install -r requirements-dev.txt
```

Verify the installation by running the unit test suite (requires no external dataset or GPU):
```bash
python -m pytest -q
```

---

## Data & pre-trained checkpoints

- **Modern dataset (`swissimage_20000`, >100 MB GitHub limit):** Provided by the hosting lab (**EPFL DHLAB / Time Machine Unit**) and derived from public swisstopo SWISSIMAGE (2021–2025) orthophotos and Sonnendach-based weak roof masks: 20,000 RGB tiles (`768×768`, `0.1 m/px`) with 3-class PNG labels (`supervision_v3_edges`: `0=background`, `1=contour`, `2=interior`) and a fixed `13,334 / 3,333 / 3,333` train/val/test split in `manifest.jsonl`. Because it is several gigabytes and lab-curated, it is not redistributed in this repository and is available from EPFL DHLAB upon request. Place it under `data/swissimage_20000/` (matching the default paths in `configs/datasets/`), or pass `--manifest` / update `"catalog"` in your JSON recipe.
- **Real 1946 aerial imagery & LiDAR (downloaded automatically):** Fetched directly from public Federal Office of Topography **swisstopo** open services (`ch.swisstopo.swissimage-product_1946`, `ch.swisstopo.swissimage`, `ch.swisstopo.swisssurface3d-raster`, `ch.swisstopo.swissalti3d`):
  - `download_tiles.py` downloads real 1946 tiles for any LV95 bounding box.
  - `calibrate_1946_recipe.py` automatically downloads and caches the 60 aligned 1946 footprints.
  - `scripts/clean_train_dataset_v2.py` automatically queries swisstopo LiDAR nDSM (`swissSURFACE3D - swissALTI3D`).
  - `scripts/compute_1946_2026_change.py` automatically fetches missing Lausanne/Ecublens 1946 and 2026 swisstopo WMS tiles.
- **Pre-trained checkpoints (>100 MB each, excluded from Git):**
  - **Public download (EPFL SWITCHdrive):** [https://drive.switch.ch/index.php/s/RkadPwjZ7GkLXdy](https://drive.switch.ch/index.php/s/RkadPwjZ7GkLXdy)
    - `colorizer_run5_last.pt` — final colorizer generator (Run 5, Epoch 25)
    - `m2f_run3_best.pt` — final 512×512 multi-scale Mask2Former + perimeter head (Run 3)
    - `model_A_m2f_clean/` and `model_B_m2f_1946rand/` — Models A & B (`Mask2Former` instance segmentation)
  - **SAM ViT-B checkpoint (for label cleaning only):** download `sam_vit_b_01ec64.pth` from the [official Meta Segment Anything repository](https://github.com/facebookresearch/segment-anything#model-checkpoints).

---

## Quick demo (no `swissimage_20000` required)

External users without local access to `swissimage_20000` can verify the entire codebase and run real 1946 inference in ~2 minutes:

```bash
# 1. Run the automated unit test suite (195 tests on synthetic data; no GPU or dataset needed)
python -m pytest -q

# 2. Download 5 real 1946 Lausanne aerial tiles directly from public swisstopo WMTS
python download_tiles.py --bbox 2537500 1152000 2538800 1153000 \
  --output data/lausanne_1946_sample --max-tiles 5

# 3. Colorize those real 1946 tiles using colorizer_run5_last.pt from SWITCHdrive
python colorize.py \
  --checkpoint checkpoints/colorizer_run5_last.pt \
  --input data/lausanne_1946_sample/tiles --recursive \
  --input-scale 3.333 --tile-size 256 --overlap 64 \
  --output runs/demo_colorized --save-comparison

# 4. Run real 1946 vs. 2026 roof change mapping on Lausanne & Ecublens (auto-fetches swisstopo WMS tiles)
python scripts/compute_1946_2026_change.py \
  --checkpoint checkpoints/m2f_run3_best.pt \
  --output-dir runs/demo_change_analysis
```

You can also inspect live aligned 1946/2026 swisstopo maps interactively without any local dataset via `python view_dataset.py --port 8765`, or run `python predict_1946.py --model-dir checkpoints/model_B_m2f_1946rand --output runs/pred_1946.png`.

---

## Reproducing the report results

All commands below assume execution from the repository root with `swissimage_20000` at `data/swissimage_20000/manifest.jsonl` (adjust paths as needed).

### 1. Physics calibration of the 1946 degradation recipe (Section III-A, Table I)
```bash
python calibrate_1946_recipe.py \
  --catalog data/swissimage_20000/manifest.jsonl \
  --samples 60 --seed 42 \
  --cache-dir cache_1946_calibration \
  --compare-recipe configs/datasets/colorization_1946_custom.json \
  --output-recipe configs/datasets/colorization_1946_calibrated.json \
  --report-dir runs/calibration_1946
```

### 2. Historical image colorization (Section III-B, Table V, Fig. 4)
```bash
# Pre-training (Run 4, calibrated orthochromatic recipe, 40 epochs)
python train_colorization.py \
  --config configs/colorization_resnet34_gan.json \
  --dataset-config configs/datasets/colorization_1946_calibrated.json \
  --output runs/color_run4_calibrated

# Download unlabeled real 1946 tiles (Bern & Morges for training adaptation; Lausanne for unseen visual testing)
python download_tiles.py --bbox 2598125 1197000 2602500 1200000 \
  --output data/train_1946_unlabeled/bern --max-tiles 100
python download_tiles.py --bbox 2526500 1150500 2529500 1152500 \
  --output data/train_1946_unlabeled/morges --max-tiles 100
python download_tiles.py --bbox 2537500 1152000 2538800 1153000 \
  --output data/lausanne_1946_sample --max-tiles 10

# Unpaired real-1946 adaptation (Run 5, warm-started from Run 4 best.pt, 25 epochs)
python train_colorization.py \
  --config configs/colorization_resnet34_real1946_adapt.json \
  --init-generator runs/color_run4_calibrated/best.pt \
  --real-1946-dir data/train_1946_unlabeled \
  --epochs 25 \
  --output runs/color_run5_adapt

# Inference on unseen 1 m/px 1946 tiles (final Epoch 25 last.pt, 3.333x -> 0.3 m/px)
python colorize.py \
  --checkpoint runs/color_run5_adapt/last.pt \
  --input data/lausanne_1946_sample/tiles --recursive \
  --input-scale 3.333 --tile-size 256 --overlap 64 \
  --output runs/colorized_lausanne --save-comparison
```

### 3. Instance segmentation — Models A & B (Section III-C, Table II)
```bash
# Warm-up (simple degradation, 23 epochs)
python train_mask2former.py \
  --dataset-config configs/datasets/provided_roofs.json \
  --degrade --time-budget-min 360 --seed 42 \
  --output runs/m2f-warmup

# 120 min fine-tuning for Model A (clean) and Model B (1946 calibrated randomized recipe)
python train_mask2former.py \
  --dataset-config configs/datasets/provided_roofs.json \
  --model-name runs/m2f-warmup/best --lr 5e-5 --time-budget-min 120 --seed 42 \
  --output runs/m2f-clean

python train_mask2former.py \
  --dataset-config configs/datasets/roofs_1946_domain_rand.json \
  --model-name runs/m2f-warmup/best --lr 5e-5 --time-budget-min 120 --seed 42 \
  --output runs/m2f-1946rand

# Threshold sweep on validation & test evaluation (threshold 0.9)
python evaluate_mask2former.py \
  --model-dir runs/m2f-1946rand/best \
  --dataset-config configs/datasets/roofs_1946_domain_rand.json \
  --split test --score-thr 0.9 --output runs/m2f-1946rand/eval_test_1946rand.json
```

### 4. Label cleaning & final 512×512 segmentation model — Run 3 (Sections III-D–E, Table III)
```bash
# (a) Train Run 1 teacher on uncleaned labels
torchrun --standalone --nproc_per_node=2 train_m2f.py \
  --manifest data/swissimage_20000/manifest.jsonl \
  --output runs/m2f_run1 --img-size 512 --batch-size 8 --grad-accum 1 \
  --epochs 14 --lr 1e-4 --degrade-mode mixed --clean-prob 0.15 \
  --instance-mode merged --seed 42

# (b) Clean all 13,334 training tiles non-destructively (Rigid-SAM + Run 1 + swisstopo LiDAR nDSM)
python scripts/clean_train_dataset_v2.py \
  --manifest data/swissimage_20000/manifest.jsonl \
  --run1-ckpt runs/m2f_run1/best.pt \
  --sam-ckpt checkpoints/sam_vit_b_01ec64.pth \
  --output-dir data/cleaned_train_labels_v2 --use-ndsm

# (c) Train final Run 3 on 2 GPUs (DDP) with cleaned labels + ignore masks (or run scripts/run3_ddp_gpu02.sh)
torchrun --standalone --nproc_per_node=2 train_m2f.py \
  --manifest data/swissimage_20000/manifest.jsonl \
  --label-dir-override data/cleaned_train_labels_v2/labels \
  --output runs/m2f_run3 --img-size 512 --batch-size 8 --grad-accum 1 \
  --epochs 20 --lr 1e-4 --degrade-mode mixed --clean-prob 0.15 \
  --instance-mode merged --seed 42

# (d) Multi-scale test evaluation (1,000 tiles: 1946rand and clean)
python eval_m2f.py \
  --checkpoint runs/m2f_run3/best.pt --manifest data/swissimage_20000/manifest.jsonl \
  --split test --degrade-mode 1946rand --max-samples 1000 \
  --scales 1.0 1.5 --scale-weights 0.55 0.45 --overlap 0.5 --seed 42 \
  --output-json runs/m2f_run3/eval_test_1946rand.json

python eval_m2f.py \
  --checkpoint runs/m2f_run3/best.pt --manifest data/swissimage_20000/manifest.jsonl \
  --split test --degrade-mode clean --max-samples 1000 \
  --scales 1.0 1.5 --scale-weights 0.55 0.45 --overlap 0.5 --seed 42 \
  --output-json runs/m2f_run3/eval_test_clean.json

# (e) Real 1946 vs. 2026 building change analysis (Lausanne, Ecublens, and 60 nationwide pairs)
python scripts/compute_1946_2026_change.py \
  --checkpoint runs/m2f_run3/best.pt --data-root data/swissimage_20000 \
  --cal-dir cache_1946_calibration --output-dir runs/change_analysis_1946_2026
```

---

## Further documentation

For the lower-level dataset builder API, `download_tiles.py` options, `train.py` baseline CLI, colorizer architectures, and the browser viewer / SAM manual labeling workbench, see [docs/DETAILS.md](docs/DETAILS.md).
