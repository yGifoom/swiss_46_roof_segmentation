"""Integration tests need rasterio; no external data or downloads."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

rasterio = pytest.importorskip("rasterio")
from rasterio.transform import from_origin

from roof_segmentation.data import RoofDataset, Tile, make_loader


def test_downloaded_jpeg_georeferencing(tmp_path):
    from PIL import Image
    from roof_segmentation.download import Grid, write_georeferencing

    grid = Grid("25", 1, 2420000, 1350000, 256, 256, 1875, 1250, "1946", "unused")
    path = tmp_path / "tile.jpeg"
    Image.new("L", (256, 256), 123).save(path)
    write_georeferencing(path, grid, 1, 1)
    with rasterio.open(path) as src:
        assert src.crs == rasterio.crs.CRS.from_epsg(2056)
        assert src.transform == from_origin(2420256, 1349744, 1, 1)
    dataset = RoofDataset([Tile(path)], split="all", patch_size=256, require_labels=False)
    assert dataset[0]["image"].shape == (1, 256, 256)


@pytest.fixture
def tile(tmp_path):
    profile = dict(driver="GTiff", width=32, height=16, count=1, dtype="uint8",
                   transform=from_origin(2600000, 1200000, 1, 1), crs="EPSG:2056")
    image, labels = tmp_path / "image.tif", tmp_path / "mask.tif"
    values = np.full((16, 32), 128, dtype=np.uint8)
    with rasterio.open(image, "w", **profile) as dst:
        dst.write(values, 1)
    values[:] = 0
    values[2:8, 2:8] = 255
    with rasterio.open(labels, "w", **profile) as dst:
        dst.write(values, 1)
    return Tile(image, labels)


def test_spatial_split_and_binary_mask(tile):
    train = RoofDataset([tile], patch_size=8, split="train", val_fraction=0.25)
    val = RoofDataset([tile], patch_size=8, split="val", val_fraction=0.25)
    assert len(train) == 6 and len(val) == 2
    assert {w[2] for w in train.windows}.isdisjoint({w[2] for w in val.windows})
    sample = train[0]
    assert sample["image"].shape == (1, 8, 8)
    assert sample["image"].mean().item() == pytest.approx(128 / 255)
    assert sample["mask"].sum().item() == 36
    assert sample["valid"].all()


def test_invalid_patches_are_never_loaded_by_dataloader(tile, monkeypatch):
    with rasterio.open(tile.labels, "r+") as dst:
        values = dst.read(1)
        values[:8, :8] = 99  # This entire label patch is unknown.
        values[:4, 8:12] = 99  # Keep this partially valid background patch.
        dst.nodata = 99
        dst.write(values, 1)
    with rasterio.open(tile.image, "r+") as dst:
        values = dst.read(1)
        values[8:, 16:24] = 0  # A separate patch has no valid imagery.
        dst.nodata = 0
        dst.write(values, 1)

    image_reads = []
    image_mask_reads = []
    original_open = rasterio.open

    class ImageReader:
        def __init__(self, reader):
            self.reader = reader

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return self.reader.__exit__(*args)

        def __getattr__(self, name):
            return getattr(self.reader, name)

        def read(self, *args, window, **kwargs):
            image_reads.append((window.row_off, window.col_off))
            return self.reader.read(*args, window=window, **kwargs)

        def read_masks(self, *args, window, **kwargs):
            image_mask_reads.append((window.row_off, window.col_off))
            return self.reader.read_masks(*args, window=window, **kwargs)

    def track_image_reads(path, *args, **kwargs):
        reader = original_open(path, *args, **kwargs)
        return ImageReader(reader) if Path(path) == tile.image else reader

    monkeypatch.setattr(rasterio, "open", track_image_reads)
    dataset = RoofDataset([tile], split="all", patch_size=8)
    assert len(dataset) == 6
    assert dataset.skipped_invalid_patches == 2
    assert not image_reads  # Indexing uint imagery checks validity masks only.
    assert (0, 0) not in image_mask_reads  # Label validity rejected it first.
    assert (0, 0, 8) in dataset.windows  # Partly valid background is retained.

    loader = make_loader(dataset, batch_size=2)
    for _ in range(2):
        for batch in loader:
            assert batch["valid"].flatten(1).any(dim=1).all()
            assert batch["mask"][batch["valid"]].sum() == 0  # Background stays useful.
    assert len(image_reads) == 12
    assert (0, 0) not in image_reads and (8, 16) not in image_reads


def test_zero_valid_metadata_skips_files_entirely(tile):
    missing = Tile(Path("does-not-exist.tif"), Path("does-not-exist-mask.tif"), valid_pixels=0)
    dataset = RoofDataset([missing, tile], split="all", patch_size=8)
    assert len(dataset) == 8 and dataset.skipped_invalid_tiles == 1
    assert all(index == 1 for index, _, _ in dataset.windows)
    with pytest.raises(ValueError, match="No valid labeled patches"):
        RoofDataset([missing], split="all", patch_size=8)


@pytest.mark.parametrize("source", ["image", "labels"])
def test_unmarked_nan_patches_are_filtered(tile, source):
    path = getattr(tile, source)
    with rasterio.open(path) as src:
        profile = src.profile
        values = src.read(1).astype(np.float32)
    profile.update(dtype="float32")
    values[:8, :8] = np.nan
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(values, 1)
    dataset = RoofDataset([tile], split="all", patch_size=8)
    assert len(dataset) == 7 and dataset.skipped_invalid_patches == 1
    assert (0, 0, 0) not in dataset.windows


def test_all_invalid_masks_fail_during_indexing(tile):
    with rasterio.open(tile.labels, "r+") as dst:
        dst.nodata = 99
        dst.write(np.full((16, 32), 99, dtype=np.uint8), 1)
    with pytest.raises(ValueError, match="No valid labeled patches"):
        RoofDataset([tile], patch_size=8)


def test_unlabeled_data_is_only_allowed_explicitly(tile):
    unlabeled = Tile(tile.image)
    with pytest.raises(ValueError, match="No roof labels"):
        RoofDataset([unlabeled], patch_size=8)
    data = RoofDataset([unlabeled], patch_size=8, require_labels=False)
    assert not data[0]["valid"].any()


def test_vector_rasterization_and_metadata_guard(tile, tmp_path):
    polygon = {"type": "Polygon", "coordinates": [[[2600002, 1199998], [2600008, 1199998],
                  [2600008, 1199992], [2600002, 1199992], [2600002, 1199998]]]}
    labels = tmp_path / "roofs.geojson"
    labels.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": polygon, "properties": {}}]}))
    data = RoofDataset([Tile(tile.image, labels, label_crs="EPSG:2056")], patch_size=8)
    assert data[0]["mask"].sum().item() == 36
    with pytest.raises(ValueError, match="extent metadata"):
        RoofDataset([Tile(tile.image, tmp_path / "ExportFootprint.shp")], patch_size=8)


def test_raster_alignment_is_required(tile, tmp_path):
    with rasterio.open(tile.labels, "r+") as dst:
        dst.transform = from_origin(2600010, 1200000, 1, 1)
    with pytest.raises(ValueError, match="must match"):
        RoofDataset([tile], patch_size=8)


def test_cli_training_and_resume(tile, tmp_path):
    repo = Path(__file__).resolve().parents[1]
    config = json.loads((repo / "configs/baseline.json").read_text())
    manifest = tmp_path / "tiles.json"
    manifest.write_text(json.dumps([{"image": str(tile.image), "labels": str(tile.labels)}]))
    config.update(manifest=str(manifest), output=str(tmp_path / "run"), epochs=1, device="cpu")
    config["data"]["patch_size"] = 8
    config["model"] = {"name": "tiny_fcn", "kwargs": {"width": 2}}
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    command = [sys.executable, str(repo / "train.py"), "--config", str(config_path)]
    test_environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    subprocess.run(command, cwd=repo, env=test_environment, check=True, timeout=60)
    checkpoint = tmp_path / "run/last.pt"
    assert checkpoint.exists() and (tmp_path / "run/best.pt").exists()
    config["epochs"] = 2
    config_path.write_text(json.dumps(config))
    subprocess.run(command + ["--resume", str(checkpoint)], cwd=repo, env=test_environment, check=True, timeout=60)
    records = [json.loads(line) for line in (tmp_path / "run/metrics.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in records] == [1, 2]
