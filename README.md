# Swiss roof segmentation

PyTorch scaffolding with modular datasets for roof segmentation, colorization,
and super-resolution. The root `train.py` implements binary segmentation training;
GAN and super-resolution trainers can consume the same dataset interface.

## Modular dataset constructor

Use `roof_segmentation.datasets.build_dataset()` or `build_dataloader()` with a
JSON recipe. Three recipes already import the supplied SWISSIMAGE JSONL catalog
and preserve its established train/validation/test assignments:

| Recipe in `configs/datasets/` | Input | Target |
| --- | --- | --- |
| `provided_roofs.json` | Modern RGB | Selected binary roof mask with label-validity exclusions |
| `provided_colorization.json` | Grayscale derived from RGB | Original RGB, normalized for a GAN |
| `provided_super_resolution.json` | Degraded 64×64 RGB | Clean 256×256 RGB |

```python
from roof_segmentation.datasets import build_dataset, build_dataloader

dataset = build_dataset("configs/datasets/provided_roofs.json", split="train")
loader = build_dataloader("configs/datasets/provided_super_resolution.json",
                          split="train", batch_size=4, workers=2)
for epoch in range(10):
    loader.dataset.set_epoch(epoch)
    for batch in loader:
        inputs, targets, valid = batch["input"], batch["target"], batch["valid"]
        # Pass these to your task-specific model and masked loss.
```

Every sample provides `input`, `target`, boolean `input_valid`/`valid`, scene and
target IDs, source names, task, and a `paired` flag. Images are float CHW tensors;
validity is 1HW on the corresponding image/target grid. Binary segmentation
targets are float 1HW. `encoding="classes", num_classes=3` produces long HW
targets for multiclass loss. Segmentation also has `image`/`mask` aliases for
the existing engine. Roof-label confidence is independent of image validity:
an image excluded from segmentation can still train a reconstruction model.

```bash
python inspect_dataset.py --config configs/datasets/provided_super_resolution.json
python train.py --config configs/baseline.json \
  --dataset-config configs/datasets/provided_roofs.json --output runs/modern-roofs
```

The training CLI infers input channels, advances augmentation epochs, and records
the recipe for resume. Its loss supports binary segmentation. GAN, multiclass,
and reconstruction training loops remain separate work. The legacy `--manifest`
GeoTIFF interface is also retained.

### Catalog and source selection

`catalog.example.json` shows how to list registered scenes with `id`, `split`,
optional spatial `group`, an `images` dictionary keyed by source (`1946` and
`2026`, or `modern` for the supplied collection), and a `masks` dictionary keyed by annotation source/version.
The catalog accepts JSON lists, `{ "scenes": [...] }`, or JSONL. Source names
are logical aliases: the supplied `modern` imagery actually dates from
2021/2023/2024/2025. Renaming it does not establish a 2026 acquisition date.

An asset is a path string or an object with `path` and optional `validity`,
`valid_pixels`, one-based `bands`, `scale` (default 255), `reader`, and virtual
`window=[col,row,width,height]`. Its optional `bounds=[minX,minY,maxX,maxY]` and
`crs` describe that selected crop. Paths resolve relative to the catalog and can
be absolute or contain `~`/environment variables. Recipe catalog paths resolve
relative to the recipe file; dictionary API recipes use the working directory.

`mask_sources=["manual_1946", "automatic_modern"]` selects the first available
source per scene, skipping sources with a known zero valid-pixel count. A partial
manual mask retains its own validity; selection does not merge it with automatic
labels. `label_maps` specifies each source's raw-to-target class mapping:
{0:0,1:1,2:1} merges contour/interior into roof, while an identity map preserves
classes. Raw 255 is ignored by default; 0/255 foreground masks can declare
`ignore_values=[]` and a {0:0,255:1} map. Unknown valid classes raise an error.

Masks should declare their imagery `reference`. Using a modern mask on historical
imagery requires `allow_cross_year_masks=true`. Add future hand annotations under
new, preferably versioned, source names. The historical `.example.json` recipes
illustrate this selection; replace their placeholder paths with real data.

### Pairing, transformations and validity

`pairing="paired"` selects assets from one scene. They need matching declared
bounds/CRS or an explicit `aligned=true` assertion. Different native resolutions
are supported by mapping patch extents between registered crops. Registration
and reprojection must be performed beforehand; resizing does not register images
or establish unchanged buildings across years. Duplicate IDs and explicitly
grouped scenes crossing splits are rejected.

`pairing="self"` makes a clean target from the same source before degradation.
`pairing="unpaired"` samples target-domain images independently from the same
split and returns `paired=false`. Such targets are GAN domain examples rather
than pixel reconstruction ground truth.

Order: native `patch_size`/asset window → common `size` → shared geometry →
independent input/target transforms. Native patches do not overlap; incomplete
edge patches are omitted. Image resize uses bilinear interpolation; class masks
use nearest-neighbour interpolation.

- Shared geometry: `flip`, `rotate90`, `random_crop`, `resize`. These update
  images, targets and validity together. Random crops retain supervision;
  unpaired domains crop independently. Rotate90 requires square samples.
- Image operations: `grayscale` (1 or 3 channels), `downscale`, `resize`,
  `color_jitter` (brightness/contrast/saturation), `brightness`, `contrast`, `exposure`, `gain`, `gamma`,
  `gaussian_noise`, `normalize`.
  Mask targets cannot receive image target transforms.
- `exposure` uses `stops` (EV): +1 doubles intensity, -1 halves it. `gain`
  applies `image * factor + offset`. Both clip to [0,1]. `gamma` applies
  `image ** gamma`; values below 1 brighten midtones. These deterministic
  operations also run during evaluation by default. Apply them before normalization.
- Separate `brightness` and `contrast` operations take a deterministic `factor`:
  1 leaves the image unchanged, values below 1 reduce the effect, and values above
  1 increase it. Brightness multiplies intensity; contrast scales deviations from
  the mean luminance of valid pixels. Both clip to [0,1] and run before normalization.
  Color jitter retains its separate random brightness/contrast magnitudes.
- `downscale` accepts integer `factor` and optional `restore_size=true`, useful
  for degrading a segmentation input while preserving its dimensions. Dimensions
  must divide by the factor. Apply jitter/noise before normalization.

Random transforms default to train-only; deterministic grayscale/downscale also
apply during evaluation. Set `train_only=false` for a fixed stochastic evaluation
degradation. Call `set_epoch(epoch)` for changing training augmentation. Randomness
depends on seed, scene, patch and epoch, independently of access order or worker
count. The loader uses nonpersistent workers so epoch changes reach worker copies.

Zero-valid metadata excludes files before opening imagery. Other candidates are
indexed using annotation/validity masks and deterministic spatial validity checks.
Fully invalid patches stay out of the loader; valid background remains included.
Custom/stochastic transforms that destroy all usable pixels raise an error.
Pillow reads prepared PNG/JPEG crops, and Rasterio supplies windowed TIFF reads.
Use native patches or virtual windows for large rasters; reads over 4096×4096
pixels are refused. Transformations run lazily without saving dataset copies.

Extend `AssetReader`, `ImageTransform`, or `SharedTransform` and register it in
`READERS`, `IMAGE_TRANSFORMS`, or `SHARED_TRANSFORMS`. Spatial image transforms
also implement `validity()` to support filtering before image decoding.

## Sample data

The extracted sample currently lives in `../sample_data_46/` beside this repo.
It contains a **4375 × 3000, one-band grayscale GeoTIFF**, with a 1 m pixel
spacing. `ExportFootprint.shp` is the orthophoto tile boundary; its attributes
describe the image filename, tile identifier and flight year.
`ExportPerimeter.shp` is a separate area boundary. **Neither is a roof label.**
The loader rejects these two files as annotations. Actual roof labels are needed
before training. The sample manifest only supports the dry run below.

The sample TIFF has a geotransform but no embedded CRS keys. Its accompanying
projection file identifies Swiss LV95; `configs/sample.json` explicitly supplies
`EPSG:2056`. Confirm this for additional data rather than assigning it blindly.

## Download an area in batches

`download_tiles.py` retrieves the public **SWISSIMAGE HIST 1946 WMTS layer** with
HTTP GET requests. It requires only Python 3.10+ and its standard library: no
PyTorch, virtual environment or dependency installation is needed to download.
Use a dedicated output directory on a filesystem with enough space.

The public service exposes JPEG map tiles, rather than the original grayscale
TIFF product in the sample. Swisstopo's
[product page](https://www.swisstopo.admin.ch/en/orthoimage-swissimage-hist-1946)
describes ordering original TIFF data separately. The downloader follows the
[WMTS API](https://docs.geo.admin.ch/visualize-data/wmts.html), reads the live
capabilities to find this layer's grid and time, and defaults to its source
resolution of 1 m/pixel. Each tile is 256 × 256 pixels. JPEG is already lossy;
the script saves the received bytes without recompressing them.

First inspect an area corresponding to the sample, without downloading imagery
or writing any files. The four coordinates are **LV95 metres (EPSG:2056)** in
`minX minY maxX maxY` order, not longitude/latitude:

```bash
python3 download_tiles.py \
  --bbox 2598125 1197000 2602500 1200000 \
  --output data/bern-1946 --dry-run
```

Then download at most 20 new tiles:

```bash
python3 download_tiles.py \
  --bbox 2598125 1197000 2602500 1200000 \
  --output data/bern-1946 --max-tiles 20
```

Repeat the same command to download the next batch. Completed tiles are skipped;
an interrupted tile is fetched again from its beginning. Omitting `--max-tiles`
continues until the selected area is complete or a storage limit is reached.
`--max-gb` defaults to **1 GB of total tracked JPEG data**, including previous
runs, and `--min-free-gb` leaves at least **0.5 GB** available. Both use decimal
GB. The image budget excludes small sidecars and the SQLite index; the free-space
check uses the filesystem's actual available space.

For a larger area on the cluster, raise the total budget and choose a suitable
output path. This example permits up to 10 GB; the actual size depends on the
area and JPEG compression, so it may finish below that limit:

```bash
python3 download_tiles.py \
  --bbox 2580000 1160000 2660000 1240000 \
  --output /path/with/space/swissimage-1946 \
  --max-gb 10 --min-free-gb 2 --max-tiles 1000
```

The downloader makes sequential requests at one request per second by default.
It retries transient network failures, HTTP 429 and selected 5xx responses with
backoff, respecting `Retry-After`. Unavailable or invalid tiles are reported;
successful tiles are retained, and the process exits nonzero if any tiles failed.
Storage/batch limits are normal stopping conditions. Errors can be retried by
rerunning the same command. A file lock prevents concurrent writers to one output
directory. Keep request volume moderate: the
[FSDI operating conditions](https://www.geo.admin.ch/en/general-terms-of-use-fsdi)
discourage high-intensity crawling and recommend the download service for bulk
offline datasets; use swisstopo's original-data provision route for large-scale
acquisition rather than treating the map service as an unrestricted bulk API.

The output contains:

- `tiles/<zoom>/<column>/<row>.jpeg`: received imagery, streamed through a
  temporary `.part` file and atomically published after size/framing checks.
- `.jgw` world files and `.jpeg.aux.xml` GDAL sidecars: pixel location and
  EPSG:2056 georeferencing. Keep these beside their JPEGs.
- `downloads.sqlite3`: completed tile URLs, sizes and SHA-256 hashes for resume.
  Normal resume checks file sizes; `--verify-existing` also checks hashes.
- `source.json` and `capabilities.xml`: area, grid and service metadata. A later
  run must use the same area/grid for this directory; other areas need a new one.
  `--capabilities /path/to/capabilities.xml` reuses a saved service description
  rather than fetching the current metadata.
- `manifest.json`: image-only records accepted by the training script's dry run.
  It is refreshed at the end of each run, including a normal Ctrl-C interruption.
  SQLite records completion after every tile, including before a hard shutdown.

Tiles cover the requested rectangle and can extend beyond its edges. A grid
intersection does not guarantee historical imagery coverage: border areas and
survey gaps may be blank or unavailable. JPEG map tiles have no authoritative
nodata mask; the downloader does not infer one from black/white pixel values.
They also **do not contain roof annotations**. Add actual labels to a copy of
the generated manifest before training. The loader reads georeferenced JPEGs as
well as TIFFs through Rasterio. For these 256-pixel images, set `patch_size` to
128 or smaller for the current per-image train/validation split, or combine tiles
into larger scenes before using 256-pixel patches. For final evaluation, use
geographically separate regions.

## Setup later, on the cluster

### EPFL dhlabsrv1 setup

Everyone uses the existing team environment and SAM checkpoint under
`/rcp-scratch/students/giovanni_matteo_emma/.santanto/`. From your own repository
clone on the server, activate it with:

```bash
source scripts/use_shared_environment.sh
python view_dataset.py --port 0
# Or run training from this same activated environment:
python train.py --config configs/baseline.json \
  --dataset-config configs/datasets/provided_roofs.json --output runs/my-experiment
```

The activation script installs nothing and does not change permissions or startup
files. It selects the shared Python environment, SAM checkpoint and annotation
catalog. Temporary files and compiler/download caches get per-user subdirectories
inside `.santanto`; they do not consume home storage. Each person should start a
viewer on a free server port (`--port 0`) and use their printed SSH tunnel command;
the command uses their own server login. All viewers save manual work in
`.santanto/manual_annotations`, with a shared writer lock and revision checks.
New annotation files/directories inherit that folder's sharing permissions, so
one person's restrictive umask does not prevent the next person saving labels.

A copy of the activation script is also available on the server before these
changes are pushed:

```bash
source /rcp-scratch/students/giovanni_matteo_emma/.santanto/setup/use_shared_environment.sh
```

`bash scripts/setup_epfl_environment.sh` now verifies/activates this existing
shared setup in its subprocess and prints the source command above. It does not
reinstall shared packages. The older installer remains available explicitly as
`bash scripts/setup_epfl_environment.sh --private [scratch-directory]`; that creates
`.<username>-private`, so it cannot accidentally reset `.santanto` permissions.
It pins PyTorch 2.10.0/CUDA 12.6 for this server and uses uv without modifying
system Anaconda. Large environments and caches remain on scratch. Codex account
authentication/configuration remains in each person's home and is not shared.

Codex itself is already installed at `~/.local/bin/codex`. On this Ubuntu 24.04
host, its bundled bubblewrap helper fails to configure the sandbox network
namespace while `kernel.apparmor_restrict_unprivileged_userns=1` is active.
The supported administrator fix installs the distribution bubblewrap package
and loads its specific AppArmor profile, following the
[Codex sandbox setup guide](https://learn.chatgpt.com/docs/sandboxing#prerequisites):

For a **user-level source build**, the reproducible installer resolves missing
Meson/Ninja and C library development dependencies into private scratch paths:

```bash
bash scripts/build_bubblewrap_user.sh
```

It builds upstream bubblewrap 0.13.1 using Meson, with SELinux support enabled.
Ubuntu's libcap, libselinux, libsepol and PCRE2 development/runtime packages are
downloaded and extracted into a private sysroot; no system packages are installed.
Optional manual-page and completion generation are disabled. The launcher at
`~/.local/bin/bwrap` uses this build, preferring `/usr/bin/bwrap` if an
administrator supplies the distribution package later.

The source build passed 26 utility subtests; the five sandbox test groups were
skipped because namespace setup is restricted on this host. Both direct bwrap
and Codex sandbox smoke tests still fail with permission errors (uid mapping or
network loopback setup). This establishes a host policy blocker after resolving
the user-level build dependencies. The AppArmor profile requires an administrator.

The administrator-only path is:

```bash
# Requires the server administrator's sudo privileges.
sudo bash scripts/fix_codex_sandbox_ubuntu.sh
```

The script does not disable AppArmor, change the global namespace restriction,
or turn off Codex sandboxing. Retest from the normal user account with
`codex sandbox linux -- /bin/true`; a successful `codex doctor` report alone does
not verify that sandboxed commands can run.

After activating the project environment, `python scripts/verify_epfl_environment.py`
checks installed versions, a tiny CUDA forward/backward calculation, and the
hashes and readability of one delivered image/label/validity triple. It writes
its report to the private scratch `setup/environment-verification.json`.

The supplied dataset is at
`/rcp-scratch/students/giovanni_matteo_emma/swissimage_20000/`, also exposed by
`ROOF_DATA_ROOT`. It has 20,000 **modern** RGB 768×768 crops (2021/2023/2024/2025),
three-class PNG labels (background/contour/interior), separate validity masks,
and fixed train/validation/test splits of 13,334/3,333/3,333. Respect those splits
and supervise only valid pixels. The modular factory now imports these inputs
directly. Its provided binary recipe merges contour/interior; retaining three
classes requires a multiclass model/loss. Dependency installation does not alter
the dataset or start training.

### Meaning of the supplied validity masks

The delivered dataset documents its rules in
`$ROOF_DATA_ROOT/documentation/ROOF_ALIGNMENT_METHOD.md` and
`$ROOF_DATA_ROOT/documentation/label_generation_config.json`. These are automatic
weak labels: Sonnendach building geometry is translated to match segmentation
predictions and screened using agreement, ambiguity, sensitivity, image-edge and
collision checks. Validity means passing those supervision checks, rather than
visual image quality or a calibrated confidence probability.

- Missing predictions invalidate the entire crop, even if roofs are clearly visible.
- Uncertain matches, small roofs, incomplete border context and visibility vetoes
  retain dated fallback labels but invalidate their possible displacement region:
  the full envelope of translations within a ±8 m search square.
- Missing or post-cutoff source geometry dates exclude the building and invalidate
  its possible extent. Geometry creation/modification dates are not construction
  dates, and the image cutoff is conservatively January 1 of its nominal year.
- Source-instance overlaps and unexplained predicted foreground are also ignored;
  the latter includes a 0.5 m margin. Supported four-pixel contour bands are kept
  eligible by the delivered configuration (`invalidate_supported_boundaries=false`).

Manifest counts checked on 2026-11-22: 1,810 of 20,000 crops lack predictions;
1,851 have no valid pixels in total, including 41 with predictions. Overall
54.496% of delivered pixels are valid for supervision. The viewer's **Invalid
pixels** preset deliberately favours partially invalid examples, so that preset
does not represent average dataset coverage. The delivered manifest exposes
`prediction_available` and `building_action_counts`; the method describes more
detailed per-building audit files in the source project, which this raster copy
does not include.

### Other environments

No virtual environment or dependency installation is required to keep this source
checkout. On the cluster, choose an environment path and pip cache on a filesystem
with enough space; avoid the space-limited home directory. Python 3.10+ is required.

```bash
# Replace these paths with actual locations available on your cluster.
python3 -m venv /path/with/space/roof-env
source /path/with/space/roof-env/bin/activate
export PIP_CACHE_DIR=/path/with/space/pip-cache
# Install the cluster-appropriate PyTorch build first if your cluster requires it.
python -m pip install -r requirements.txt
```

For an image-loading and forward-pass check on the extracted sample:

```bash
python train.py --config configs/baseline.json --dry-run
```

This checks one batch and writes no checkpoints. After cloning to the cluster,
point `--manifest` at a manifest containing paths that exist there.

## Supply annotations and train

Copy `configs/labeled.example.json` to your own manifest. Each record names an
image and its roof labels. Paths may be absolute, start with `~`, or be relative
to the manifest file. Supported labels:

- An aligned binary GeoTIFF: same dimensions, affine transform and embedded CRS
  as the image. Use 0 for background and 1 or 255 for roofs. Unknown pixels need
  a distinct nodata value; do not mark background 0 as nodata.
- Polygon/MultiPolygon shapefiles with a `.prj`, or GeoJSON FeatureCollections.
  All features are treated as roofs. Set `label_crs` to override a missing CRS;
  GeoJSON defaults to EPSG:4326. Polygons are reprojected to the image CRS.
  Set `crs` if the image has none. Vector annotations must cover the complete
  image: areas outside polygons are treated as labeled background.

```json
[
  {
    "image": "/path/to/image.tif",
    "labels": "/path/to/roofs.shp",
    "crs": "EPSG:2056"
  }
]
```

```bash
python train.py --config configs/baseline.json \
  --manifest /path/to/labeled.json --output /path/with/space/runs/unet-01
```

Copy the baseline JSON for each experiment. Change `model.name` between `unet`
and `tiny_fcn`; change model width, learning rate, batch size, epochs, pixel
scaling and bands in the config. Band numbers are one-based; grayscale uses
`[1]` and RGB generally uses `[1, 2, 3]`. `scale=255` suits this 8-bit sample;
choose the scale appropriate to other imagery. JSON paths in configuration
(`manifest`, `output`) are relative to the working directory.

The loader uses north-up GeoTIFF windows and rasterizes polygon masks per patch;
it does not copy imagery or save a full-sized mask. Windowed I/O follows
[Rasterio's window reading API](https://rasterio.readthedocs.io/en/stable/topics/windowed-rw.html),
and polygon masks use its
[rasterization API](https://rasterio.readthedocs.io/en/stable/topics/features.html).
Vector geometry is held in memory and filtered by bounding box for each patch;
very large annotation sets may need a spatial index later. Raster files are opened
per sample for worker safety. Start with `workers=0`, especially on a laptop.

Patches do not overlap. For each image, the rightmost patch columns form validation
and the remaining columns form training. Incomplete right/bottom edges are omitted.
This prevents pixel overlap within each image; it does not detect overlapping
source images or remove spatial correlation across the split boundary. For final
evaluation use geographically separate data and an untouched test region.
Training applies paired horizontal/vertical flips; validation has no augmentation.
Image and raster-label nodata pixels are excluded from loss and metrics.
The supervised dataset index excludes fully invalid patches before the DataLoader
samples them. Optional `valid_pixels: 0` manifest metadata skips a whole image
without opening its files. Otherwise, indexing checks each candidate's label and
image validity masks once; floating-point rasters also need a finite-value check.
Those rejected patches are never loaded during epochs. Partially valid samples
keep their spatial structure, with invalid pixels excluded from loss and metrics.
The engine also filters fully invalid samples as a fallback for custom loaders or
data that changes after indexing. Unlabeled dry runs keep their image patches.

Each run writes `config.json`, `metrics.jsonl`, `last.pt`, and the checkpoint with
the best validation IoU, `best.pt`. Loss defaults to binary cross entropy on
logits and is configurable. IoU and Dice aggregate counts across the epoch at
the configured threshold. Matching
empty masks score 1. A new run refuses a nonempty output directory. Only two
checkpoint files are retained, although atomic saves temporarily need space for
an additional file. Set `--output` to a suitable cluster location.

To resume, increase `epochs` in the same experiment config and use:

```bash
python train.py --config configs/my-experiment.json --resume /path/to/run/last.pt
```

Repeat the same `--manifest`/`--output` overrides if used originally. Resuming
restores model, optimizer, RNG and loader shuffle state; experiment settings must
match apart from epochs, output and device. Reproducibility across different
hardware or library versions is not guaranteed. Only load trusted checkpoints.

## Add a model

Subclass `SegmentationModel` in `roof_segmentation/models/base.py`, implement
`forward(images)` and add the class to `MODELS` in `models/__init__.py`.
Inputs have shape `[B, C, H, W]`; outputs must be raw logits `[B, 1, H, W]`
at the same resolution. The training loop owns loss, optimization and metrics.
`predict_proba` applies sigmoid for inference; call `model.eval()` first.

## Loss functions

`roof_segmentation/losses/` contains the loss interface, adapters and registry.
Pass a loss when running either a training or validation epoch:

```python
from roof_segmentation.engine import run_epoch
from roof_segmentation.losses import build_loss

criterion = build_loss("bce_dice", bce_weight=0.5, dice_weight=0.5)
metrics = run_epoch(model, loader, device, optimizer=optimizer, loss_fn=criterion)
```

Available names are `bce`, `dice`, and `bce_dice`. BCE supports a scalar
`pos_weight`; Dice supports positive `smooth`. The combination accepts both
weights and both loss options. All use raw segmentation logits and exclude
invalid target pixels. Dice is soft Dice over the valid pixels of each batch.

The CLI reads the `loss` configuration and can override its name:

```json
"loss": {"name": "bce_dice", "kwargs": {"bce_weight": 0.5, "dice_weight": 0.5}}
```

```bash
python train.py --config configs/baseline.json --loss dice
```

The override uses that loss's default options. Training and validation use the
same criterion, and resume rejects changing the configured loss. Older BCE
checkpoints without loss metadata retain the BCE default.

Ordinary two-argument callables, such as `torch.nn.BCEWithLogitsLoss()`, are also
accepted as `loss_fn`; the engine passes only valid, flattened predictions and
targets. A custom spatial loss subclasses `MaskedLoss` and implements
`forward(predictions, targets, valid)` with full tensors, applying the validity
mask itself. Both interfaces must return one finite scalar mean loss. Loss
modules move to the epoch device, including their registered buffers. Reported
epoch loss is the valid-pixel-weighted average of batch losses. The engine's
metrics and model-output contract remain those of binary segmentation.

## Colorization

`roof_segmentation/colorization/` implements modular aerial image colorization
on top of the dataset builder (`train_colorization.py` and `colorize.py`). It
consumes `configs/datasets/provided_colorization.json` or any degradation recipe
exported from the browser dataset workbench (`view_dataset.py`), automatically
handling both `[0, 1]` and `[-1, 1]` normalized dataset recipes.

- **Generators**: `unet_color` (from-scratch U-Net baseline) and `resnet_unet`
  (pretrained `torchvision` ResNet18/34/50 encoder + U-Net decoder).
- **Color spaces**: `lab` (predicts `(a, b)` keeping sharp input luminance `L`,
  or `(L, a, b)` with `predict_luminance=true` to also correct exposure/noise
  shifts) and `rgb`.
- **Losses**: masked `L1` / `Smooth L1`, differentiable masked `SSIM`, optional
  `VGG16` perceptual loss, and optional conditional `PatchGAN` (Pix2Pix, with
  `lsgan`/`bce`/`hinge` and warmup `start_epoch`).
- **Metrics & visuals**: masked `PSNR`, `SSIM`, `ab_mae` (CIE Lab chroma error),
  and Hasler–Süsstrunk colorfulness, plus validation `[Input | Predicted | Target]`
  preview grids in `<output>/previews/`.

Ready-to-run experiment configs in `configs/`:
- `configs/colorization_unet.json`: `unet_color` Lab baseline (`L1 + SSIM`, no GAN)
- `configs/colorization_resnet34_gan.json`: pretrained ResNet34 U-Net + PatchGAN (`L1 + SSIM + VGG + LSGAN`)
- `configs/colorization_resnet34_domain_rand.json`: ResNet34 + PatchGAN trained with flight/JPEG/tone/blur domain randomization (`configs/datasets/colorization_1946_domain_rand.json`)
- `configs/colorization_resnet34_real1946_adapt.json`: Hybrid paired + unpaired real-1946 CycleGAN adaptation (supports `--init-generator` warm-start and `--real-1946-dir`)
- `configs/colorization_pix2pix_rgb.json`: classic RGB Pix2Pix ablation

```bash
# Quick check on one batch (writes nothing):
python train_colorization.py --config configs/colorization_unet.json --dry-run

# Train on the physically matched 1946-degraded recipe (or export your own from view_dataset.py):
python train_colorization.py --config configs/colorization_resnet34_gan.json \
  --dataset-config configs/datasets/colorization_1946_degraded.json \
  --output runs/color-resnet34-1946

# Colorize 1.0 m/px 1946 tiles at matching 0.30 m/px scale (--input-scale 3.333):
python colorize.py --checkpoint runs/color-resnet34-1946/best.pt \
  --input data/lausanne_1946_sample/tiles --recursive \
  --input-scale 3.333 --tile-size 256 --overlap 64 \
  --output runs/colorized_1946 --save-comparison

# Quantitatively fit 2026 -> 1946 film degradation (spectral RGB weights, PSF blur,
# tone curve, noise) on aligned train-split pairs and export a DatasetConfig recipe:
python calibrate_1946_recipe.py \
  --catalog /rcp-scratch/students/giovanni_matteo_emma/swissimage_20000/manifest.jsonl \
  --samples 60 --compare-recipe configs/datasets/colorization_1946_custom.json \
  --output-recipe configs/datasets/colorization_1946_calibrated.json \
  --report-dir runs/calibration_1946
```

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Tests cover model contracts, gradients, masked metrics, checkpoint serialization,
manifest resolution, spatial splitting, polygon rasterization and CLI training /
resume on generated rasters. Geospatial integration tests skip if Rasterio is not
installed. They do not require the real dataset.

## Browser dataset inspector

Start the viewer from this repository using the existing Python environment (no
additional dependencies or environment are needed):

```bash
python view_dataset.py --port 8765 \
  --catalog /rcp-scratch/students/giovanni_matteo_emma/swissimage_20000/manifest.jsonl
```

For EPFL, run that command on the server after loading your environment:

```bash
source ~/.config/roof-segmentation/env.sh
source "$ROOF_VENV/bin/activate"
# cd to your repository, then run the viewer command above
```

Keep it running. In a terminal on your laptop, open the tunnel:

```bash
ssh -N -L 8765:127.0.0.1:8765 santanto@dhlabsrv1.epfl.ch
```

Open the full URL printed by the server, including its `#token=...` fragment.
The server listens on loopback and requires this session token. Stop it with
Ctrl+C. `--port 0` selects a free server port; use that port on the right-hand
side of the tunnel. If local port 8765 is busy, choose another local port and
change the browser URL accordingly.

The listening port is reserved before importing PyTorch or loading catalog
metadata. An occupied port fails immediately with a short error; `--port 0`
avoids conflicts by letting the operating system choose a free port. Use the
tunnel command printed by the viewer. Startup failures, Ctrl+C, SIGTERM, and SSH
hangups release the reserved socket. The viewer does not stop other listeners.

Without `--catalog`, public map previews still work; the supplied catalog is
auto-detected through `ROOF_DATA_ROOT` when available. `--offline` disables map
requests and uses only local assets. No GPU is used.

- Presets cover Lausanne Cathedral and La Palud, Saint-Sulpice pier, and the
  Ecublens church at Le Motty. Random samples use the catalog when connected.
  Every click on **Random patch** draws again, excluding the previous scene when
  multiple scenes exist. Editing transforms keeps the current random draw fixed.
- Choose **1946** or **2026** as the starting or comparison source. “2026” means
  the modern collection, not a claim that every image was acquired in 2026.
  Public images come from swisstopo's [WMS](https://docs.geo.admin.ch/visualize-data/wms.html);
  both years are requested at the same LV95 footprint and output resolution.
- **Invalid pixels** selects a real partially valid annotation mask from the
  catalog, and switches to local imagery. It never fabricates missing labels.
  Toggle invalid-pixel and roof-class overlays and select the annotation source.
  Leaving this preset restores the previously selected imagery source.
  Other views also look up masks covering their exact footprint and source year.
  Missing roof masks disable the annotation controls and show an explanation;
  an image being available through WMS does not establish label coverage.
- Local presets use a catalog crop covering the requested centre. If none exists,
  explicitly enable **Nearest available catalog crop**; the viewer reports the
  distance and compares that crop's actual extent. Geographic comparison needs
  catalog assets with `bounds` and `crs="EPSG:2056"`.
- Add, reorder, disable, and edit input, shared, and target transformations.
  **Move up / Move down** buttons sit at the top of each numbered transform card;
  their order is used for both preview and recipe export.
  Shared geometry updates the reference and overlays together. Seed, augmentation
  mode, and epoch control random transforms using the training pipeline's code.
  Normalization is reversed for display; the tensor range reports raw values.
- **Pixel grid** draws actual pixel boundaries and selects 4× zoom so they are
  visible. Scroll inside the panels to inspect individual pixels, or select
  another zoom level. **Fit** hides the grid. Display zoom does not alter the
  training recipe or download additional images.
- **Import recipe**, **Export recipe**, and the JSON editor use the existing
  `DatasetConfig` format. Exports can be passed to `build_dataset()` or
  `train.py --dataset-config dataset_recipe.json`. Training task, mask preference,
  pairing, target source, and catalog are in **Training recipe settings**.
  The visual comparison source is independent of the exported training target;
  paired/unpaired target selection is performed by the training dataset.

Only selected images are requested. Public patches use a bounded 32 MiB memory
cache, so transformation edits reuse downloaded pixels; nothing is cached to
home or scratch. The catalog is read as metadata, with bounded reads for the
invalid-mask example. Importing a recipe changes the training configuration; it
does not open a different server-side catalog. Restart with `--catalog` to change
the available local assets. Public WMS previews are rendered inspection images;
register downloaded assets in a training catalog before training on those sources.

## Manual labeling window

Choose an image in the workbench and click **Label this patch**. A separate
window opens on the **original, untransformed image**, so augmentations never
change the coordinates of saved labels. Both 1946 and modern imagery work.
The existing server and SSH tunnel serve both windows; no second port is needed.

- **Click to segment**: click inside a roof for an editable outline. Additional
  clicks include more of the roof; right-click or Shift+click excludes a region.
  Pick among available proposals, then **Keep roof & new trial**. Proposals alone never
  become saved manual labels. **New roof / clear clicks** starts another object.
- **Segment Anything** uses a local SAM ViT-B checkpoint on CPU, with one cached
  image embedding. The first click on an image takes longer than refinements.
  Model scores are estimates, not measured roof-label accuracy.
- **GrabCut** is a CPU fallback with point-based color initialization. Adjust its
  search radius to contain the roof and use negative clicks to exclude neighbours.
  It is less reliable on roofs with similar colours or strong shadows.
- **Draw roof / Mark background / Mark ignore**: click vertices, then double-click
  or press Enter to finish. **Edit vertices** selects and drags existing vertices;
  double-click near an edge to insert a vertex. Delete a selected vertex using
  its button, or delete a selected polygon with Delete. Pan, zoom and undo are
  available. Ctrl/Cmd+S saves; Ctrl/Cmd+Z undoes edits; Escape cancels a draft.
- **Save annotations** writes roof polygons, an RGB reference image, a binary
  label PNG (`0=background, 1=roof`), and a separate validity PNG (`0=ignore,
  1=reviewed`). Unreviewed pixels stay invalid by default. Mark background
  examples explicitly, or select **Entire patch reviewed** only after checking
  every roof: that makes the remaining image background. Ignore polygons still
  override supervision. Holes in roof polygons stay unreviewed for partial labels.
- Saved patches can be reopened. JSON drafts can be exported/imported on the same
  image. Export the training recipe or combined catalog after saving. The catalog
  uses absolute server paths; copying its JSON does not copy the underlying data.

Manual artifacts are isolated from the delivered dataset. The default directory
is `$ROOF_TOOL_ROOT/manual_annotations` when the shared EPFL environment is loaded,
otherwise `data/manual_annotations` in the repository. Override it explicitly:

```bash
python view_dataset.py --port 0 \
  --annotation-dir /rcp-scratch/students/giovanni_matteo_emma/.santanto/manual_annotations \
  --sam-checkpoint /rcp-scratch/students/giovanni_matteo_emma/.santanto/models/sam_vit_b_01ec64.pth
```

The EPFL scratch environment has the labeling dependencies and SAM checkpoint
installed. On another machine, install `requirements-labeling.txt` into an
existing environment and choose a TorchVision build matching its PyTorch version.
Get the ViT-B checkpoint from the [official SAM repository](https://github.com/facebookresearch/segment-anything#model-checkpoints)
and store it outside a space-limited home. The app never downloads model weights
at runtime. Without SAM, GrabCut remains available if OpenCV is installed; manual
polygon drawing and saving require only the project's core dependencies.

Each save creates immutable raster revisions and atomically publishes
`<annotation-dir>/catalog.json`. Concurrent stale saves are rejected; export a
draft before reloading if another window has saved newer changes. Existing scene
IDs, imagery, automatic masks, and train/validation/test assignments are preserved;
manual masks attach as `manual_modern` / `manual_1946` (or `manual_2026` for that
catalog alias). Newly registered public patches cache only the selected image
and inherit any overlapping catalog split; footprints crossing splits are rejected.
Training recipes select the manual source explicitly. For example:

```python
from roof_segmentation.datasets import build_dataset
recipe = {
    "catalog": "/path/to/manual_annotations/catalog.json",
    "task": "segmentation", "input_source": "modern", "pairing": "paired",
    "mask_sources": ["manual_modern"], "size": 256, "encoding": "binary",
}
dataset = build_dataset(recipe, split="train")
```

These manual masks are binary, without the supplied automatic dataset's contour
class. Adding `"automatic"` after the manual source also selects unedited scenes;
source preference selects one whole mask per scene and does not fill unreviewed
manual pixels from automatic labels. The delivered image files and labels are
never overwritten. Unsaved labeling frames are limited to six in memory; save
or export a draft before opening many more images. Browser regression checks can
be run with `ROOF_BROWSER_TESTS=1 python -m pytest tests/test_viewer_browser.py`
when Chrome/Chromium and websocket-client are already installed.


### Independent click trials and cross-year review

The labeling window now lists foreground/background clicks. Select a marker or
list entry and use **Delete selected click** (or Delete); **Undo last click** and
Alt+click on a marker also remove prompts. Clicks made during inference are queued
and only the newest prompt set updates the proposal. Errors and timeouts leave
clicks editable and offer **Retry segmentation**. A displayed 64-click safeguard
applies per trial; it does not limit the number of roofs in an image.

Use **Keep roof & new trial** after reviewing each roof. This appends the accepted
polygon and starts a separate prompt set while retaining previous roofs. If a
refinement fails, **Restore last good trial** brings back the last successful
outline and its clicks for review. Candidates that do not satisfy every click
are shown with an explicit unmatched-click warning instead of rejecting every
proposal just because a negative click lies inside it. They remain proposals.

**Save completed roofs** checkpoints accepted annotations while leaving an active
trial editable. It always saves partial supervision: unmarked areas remain
ignored even if the full-patch review checkbox is selected. **Export completed
roofs** downloads a partial annotation JSON, without the active trial. The normal
**Export draft** also retains unfinished click prompts for same-frame recovery.
No unfinished proposal is silently accepted or written as a roof.

The labeling page shows the same geographic footprint in the other year, defaulting
to 1946 when labeling modern imagery. Pan and zoom are synchronized. **Current
polygons / proposal** overlays live outlines; **Training mask · current draft**
rasterizes accepted polygons with the actual training validity rules; **Training
mask · last saved** reads the committed PNG files. **Show ignored pixels** overlays
the excluded pixels. Reference errors do not disable editing the original image.
Use this comparison to check whether a modern building existed in 1946; overlaying
its outline does not automatically register that building as historical ground truth.

Manual roof/background regions create their own valid pixels and can therefore
recover supervision where the supplied *annotation* mask was invalid. Explicit
manual ignore regions and missing *image coverage* stay invalid. The original
labels and validity files are unchanged; training must select `manual_modern` or
`manual_1946` from the exported catalog to use the manual supervision.


### Roof brush for small holes

Select **Roof brush / fill holes**, set its diameter in original image pixels,
and click or drag over a missed roof region. Each dot or stroke becomes a manual
roof annotation and appears on the same-place reference image. **Undo** removes
the last stroke; selecting its annotation and choosing **Delete selected** removes
it later. Saving rasterizes the strokes into the binary roof and validity PNGs,
so painted pixels are reviewed roof rather than merely a display overlay. Brush
strokes remain editable as paths in draft exports and saved annotations. Explicit
ignore polygons and missing image coverage always remain invalid; delete an
explicit ignore polygon if you intend to review that region as roof instead.
