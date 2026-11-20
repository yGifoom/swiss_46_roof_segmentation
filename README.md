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
optional spatial `group`, an `images` dictionary keyed by source (e.g. `1926`,
`1946`, `2026`), and a `masks` dictionary keyed by annotation source/version.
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
  `color_jitter` (brightness/contrast/saturation), `gaussian_noise`, `normalize`.
  Mask targets cannot receive image target transforms.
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

`scripts/setup_epfl_environment.sh` installs the project and test dependencies
using system Python 3.12 and a private environment on the granted scratch space.
It bootstraps uv using the server's shared `/opt/anaconda3` pip, without changing
that shared installation. PyTorch is pinned to the CUDA 12.6 build of 2.10.0 for
the server's RTX 8000 cards. Environment packages, uv/pip downloads, temporary
files, CUDA, Torch and Hugging Face caches stay under
`/rcp-scratch/students/giovanni_matteo_emma/.santanto/` for this account.

```bash
bash scripts/setup_epfl_environment.sh
source ~/.config/roof-segmentation/env.sh
source "$ROOF_VENV/bin/activate"
python -m pip check
```

The setup adds a small cache-configuration snippet to `.profile` and `.bashrc`;
it does not automatically activate the Python environment. Original startup
files and an installed dependency snapshot are saved under the private scratch
directory's `setup/` subdirectory. Codex authentication and configuration remain
in home. The setup scripts and requirements have also been copied to
`~/.local/share/roof-segmentation/setup/` on the remote server, so that copy of
the installer can be run before the scaffold is pushed to the remote checkout.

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

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Tests cover model contracts, gradients, masked metrics, checkpoint serialization,
manifest resolution, spatial splitting, polygon rasterization and CLI training /
resume on generated rasters. Geospatial integration tests skip if Rasterio is not
installed. They do not require the real dataset.
