"""Windowed GeoTIFF loading; no image copies or on-disk mask generation."""
import json
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


@dataclass(frozen=True)
class Tile:
    image: Path
    labels: Path | None = None
    crs: str | None = None
    label_crs: str | None = None
    valid_pixels: int | None = None


def read_manifest(path: str | Path) -> list[Tile]:
    """Resolve paths relative to the manifest, with ~ expansion."""
    path = Path(path).expanduser().resolve()
    records = json.loads(path.read_text())
    if not isinstance(records, list) or not records:
        raise ValueError("Manifest must be a nonempty list of tile records")

    def resolve(value):
        p = Path(value).expanduser()
        return (path.parent / p).resolve() if not p.is_absolute() else p

    return [Tile(resolve(r["image"]), resolve(r["labels"]) if r.get("labels") else None,
                 r.get("crs"), r.get("label_crs"), r.get("valid_pixels")) for r in records]


def load_polygons(path: Path, source_crs, target_crs):
    import rasterio
    from rasterio.warp import transform_geom

    if path.stem.lower() in {"exportfootprint", "exportperimeter"}:
        raise ValueError(f"{path.name} is sample extent metadata, not roof annotations")
    if path.suffix.lower() == ".shp":
        import shapefile
        prj = path.with_suffix(".prj")
        source_crs = source_crs or (prj.read_text() if prj.exists() else None)
        with shapefile.Reader(str(path)) as reader:
            geometries = [s.__geo_interface__ for s in reader.iterShapes()]
    else:
        document = json.loads(path.read_text())
        if document.get("type") != "FeatureCollection":
            raise ValueError("Vector labels must be a GeoJSON FeatureCollection or shapefile")
        source_crs = source_crs or "EPSG:4326"  # RFC 7946
        geometries = [f["geometry"] for f in document["features"] if f.get("geometry")]
    if not source_crs or not target_crs:
        raise ValueError("Vector labels need a known CRS; set crs/label_crs in the manifest")
    source_crs = rasterio.crs.CRS.from_user_input(source_crs)
    target_crs = rasterio.crs.CRS.from_user_input(target_crs)
    for geom in geometries:
        if geom["type"] not in {"Polygon", "MultiPolygon"}:
            raise ValueError("Roof annotations must be polygons")
    if source_crs != target_crs:
        geometries = [transform_geom(source_crs, target_crs, g) for g in geometries]
    return geometries


class RoofDataset(Dataset):
    """Full non-overlapping patches, with a spatial holdout along image columns.

    Labels are aligned binary GeoTIFFs (0/1 or 0/255), or roof polygons.
    Vector annotations must be complete throughout each supplied image.
    Missing/nodata pixels are excluded through `valid`. Incomplete edge patches
    are omitted. Files are opened per item so workers never share GDAL handles.
    Supervised datasets index only patches containing valid pixels. Known
    valid_pixels=0 tiles are skipped without opening files; other candidates
    are checked once during indexing. Unlabeled dry runs keep all full patches.
    """

    def __init__(self, tiles: list[Tile], split: str = "train", patch_size: int = 256,
                 val_fraction: float = 0.2, bands: tuple[int, ...] = (1,),
                 scale: float = 255.0, augment: bool = False, require_labels: bool = True):
        import rasterio
        from rasterio.windows import Window
        if split not in {"train", "val", "all"}:
            raise ValueError("split must be train, val or all")
        if patch_size < 4 or not 0 < val_fraction < 1 or scale <= 0 or not bands:
            raise ValueError("Invalid patch size, validation fraction, scale or bands")
        self.tiles, self.patch_size, self.bands = tiles, patch_size, tuple(bands)
        self.scale, self.augment = scale, augment
        self.windows = []
        self.polygons = {}
        self.skipped_invalid_tiles = 0
        self.skipped_invalid_patches = 0
        for index, tile in enumerate(tiles):
            if require_labels and tile.labels is None:
                raise ValueError(f"No roof labels supplied for {tile.image}; sample extent files are not labels")
            if tile.valid_pixels is not None:
                if type(tile.valid_pixels) is not int or tile.valid_pixels < 0:
                    raise ValueError("valid_pixels must be a nonnegative integer when supplied")
                if require_labels and tile.valid_pixels == 0:
                    self.skipped_invalid_tiles += 1
                    continue
            with ExitStack() as files:
                src = files.enter_context(rasterio.open(tile.image))
                if src.transform.b or src.transform.d or src.transform.a <= 0 or src.transform.e >= 0:
                    raise ValueError("Images must use a north-up transform; reproject rotated imagery first")
                if min(bands) < 1 or max(bands) > src.count:
                    raise ValueError(f"Invalid bands {bands} for {src.count}-band image {tile.image}")
                cols, rows = src.width // patch_size, src.height // patch_size
                if split != "all" and cols < 2:
                    raise ValueError("Spatial split needs at least two patch columns per image")
                n_val = min(cols - 1, max(1, round(cols * val_fraction)))
                cut = cols - n_val
                mask = None
                if tile.labels is not None:
                    if tile.labels.suffix.lower() in {".tif", ".tiff"}:
                        mask = files.enter_context(rasterio.open(tile.labels))
                        if (mask.width, mask.height, mask.transform, mask.crs) != (src.width, src.height, src.transform, src.crs):
                            raise ValueError(f"Label raster must match image dimensions, transform and CRS: {tile.labels}")
                    else:
                        self.polygons[index] = load_polygons(tile.labels, tile.label_crs, src.crs or tile.crs)
                for row in range(rows):
                    for col in range(cols):
                        if split != "all" and (col < cut) != (split == "train"):
                            continue
                        window = Window(col * patch_size, row * patch_size, patch_size, patch_size)
                        if require_labels and not self._has_valid_pixels(src, mask, window):
                            self.skipped_invalid_patches += 1
                            continue
                        self.windows.append((index, row * patch_size, col * patch_size))
        if not self.windows:
            if self.skipped_invalid_tiles or self.skipped_invalid_patches:
                raise ValueError("No valid labeled patches available in the selected split")
            raise ValueError("No full patches available; reduce patch_size or check image dimensions")

    def _has_valid_pixels(self, image, labels, window):
        """Check supervision first, avoiding image reads for unlabeled patches."""
        valid = np.ones((self.patch_size, self.patch_size), dtype=bool)
        if labels is not None:
            valid &= labels.read_masks(1, window=window) > 0
            if np.issubdtype(np.dtype(labels.dtypes[0]), np.floating):
                valid &= np.isfinite(labels.read(1, window=window))
            if not valid.any():
                return False
        valid &= (image.read_masks(self.bands, window=window) > 0).all(axis=0)
        if not valid.any():
            return False
        if any(np.issubdtype(np.dtype(image.dtypes[band - 1]), np.floating) for band in self.bands):
            values = image.read(self.bands, window=window).astype(np.float32) / self.scale
            valid &= np.isfinite(values).all(axis=0)
        return bool(valid.any())

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        import rasterio
        from rasterio.features import bounds, rasterize
        from rasterio.windows import Window
        tile_index, row, col = self.windows[index]
        tile = self.tiles[tile_index]
        size = self.patch_size
        window = Window(col, row, size, size)
        with rasterio.open(tile.image) as src:
            image = src.read(self.bands, window=window).astype(np.float32) / self.scale
            valid = (src.read_masks(self.bands, window=window) > 0).all(axis=0)
            valid &= np.isfinite(image).all(axis=0)
            transform = src.window_transform(window)
            left, bottom, right, top = rasterio.windows.bounds(window, src.transform)
        image[:, ~valid] = 0
        mask = np.zeros((size, size), dtype=np.float32)
        if tile.labels is None:
            valid[:] = False
        elif tile_index in self.polygons:
            shapes = []
            for geom in self.polygons[tile_index]:
                x0, y0, x1, y1 = bounds(geom)
                if x1 >= left and x0 <= right and y1 >= bottom and y0 <= top:
                    shapes.append((geom, 1))
            if shapes:
                mask = rasterize(shapes, out_shape=(size, size), transform=transform, dtype="float32")
        else:
            with rasterio.open(tile.labels) as src:
                raw = src.read(1, window=window)
                valid &= (src.read_masks(1, window=window) > 0) & np.isfinite(raw)
                if not np.isin(raw[valid], [0, 1, 255]).all():
                    raise ValueError("Binary masks must use 0/1 or 0/255; use nodata for unknown labels")
                mask = (raw > 0).astype(np.float32)
        if self.augment:
            for axis in (0, 1):
                if torch.rand(()).item() < 0.5:
                    image, mask, valid = np.flip(image, axis + 1), np.flip(mask, axis), np.flip(valid, axis)
        return {"image": torch.from_numpy(image.copy()),
                "mask": torch.from_numpy(mask[None].copy()),
                "valid": torch.from_numpy(valid[None].copy()),
                "id": f"{tile_index}:{row}:{col}"}


def make_loader(dataset: Dataset, batch_size: int, workers: int = 0,
                shuffle: bool = False, seed: int = 42, pin_memory: bool = False) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      pin_memory=pin_memory, generator=torch.Generator().manual_seed(seed))
