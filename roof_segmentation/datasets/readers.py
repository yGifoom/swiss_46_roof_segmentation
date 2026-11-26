"""Reader interface for prepared crops and windowed geospatial imagery."""
from abc import ABC, abstractmethod

import numpy as np
import torch
from PIL import Image


class AssetReader(ABC):
    @abstractmethod
    def size(self, asset):
        """Return (height, width) of the asset's optional virtual crop."""

    @abstractmethod
    def read(self, asset, box=None):
        """Return raw CHW values; box is (col,row,width,height) within the crop."""

    @abstractmethod
    def valid(self, asset, box=None):
        """Return boolean 1HW image validity without decoding integer imagery."""


def _box(asset, full_size, box):
    height, width = full_size
    origin = asset.window or (0, 0, width, height)
    x, y, w, h = origin
    if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > width or y + h > height:
        raise ValueError(f"Asset window falls outside {asset.path}")
    if box is not None:
        bx, by, bw, bh = box
        if bx < 0 or by < 0 or bw <= 0 or bh <= 0 or bx + bw > w or by + bh > h:
            raise ValueError(f"Patch falls outside {asset.path}")
        return x + bx, y + by, bw, bh
    return origin


def _bands(values, asset):
    if asset.bands is not None:
        if not asset.bands or min(asset.bands) < 1 or max(asset.bands) > values.shape[0]:
            raise ValueError(f"Invalid one-based bands for {asset.path}")
        values = values[np.array(asset.bands) - 1]
    return _tensor(values)


def _tensor(values):
    # PyTorch 2.0 cannot wrap NumPy's uint16/uint32 image arrays directly.
    if values.dtype in (np.dtype("uint16"), np.dtype("uint32")):
        values = values.astype(np.int64)
    return torch.from_numpy(np.array(values, copy=True))


class PillowReader(AssetReader):
    """Prepared PNG/JPEG crops. Large TIFFs should use RasterReader."""

    def size(self, asset):
        if asset.shape is not None:
            _, _, width, height = _box(asset, asset.shape, None)
            return height, width
        with Image.open(asset.path) as image:
            _, _, width, height = _box(asset, (image.height, image.width), None)
        return height, width

    def read(self, asset, box=None):
        with Image.open(asset.path) as image:
            x, y, w, h = _box(asset, (image.height, image.width), box)
            values = np.array(image.crop((x, y, x + w, y + h)))
        values = values[None] if values.ndim == 2 else values.transpose(2, 0, 1)
        return _bands(values, asset)

    def valid(self, asset, box=None):
        # Standard JPEG/PNG files cannot be floating-point mode "F"; when shape
        # metadata is provided by the manifest, avoid opening thousands of files over NFS.
        if asset.shape is not None and asset.path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            _, _, w, h = _box(asset, asset.shape, box)
            return torch.ones(1, h, w, dtype=torch.bool)
        with Image.open(asset.path) as image:
            _, _, w, h = _box(asset, (image.height, image.width), box)
            floating = image.mode == "F"
        return torch.isfinite(self.read(asset, box).float()).all(0, keepdim=True) if floating else torch.ones(1, h, w, dtype=torch.bool)


class RasterReader(AssetReader):
    def size(self, asset):
        import rasterio
        with rasterio.open(asset.path) as image:
            _, _, width, height = _box(asset, (image.height, image.width), None)
        return height, width

    def read(self, asset, box=None):
        import rasterio
        from rasterio.windows import Window
        with rasterio.open(asset.path) as image:
            window = Window(*_box(asset, (image.height, image.width), box))
            bands = asset.bands or tuple(image.indexes)
            if min(bands) < 1 or max(bands) > image.count:
                raise ValueError(f"Invalid one-based bands for {asset.path}")
            values = image.read(bands, window=window)
        return _tensor(values)

    def valid(self, asset, box=None):
        import rasterio
        from rasterio.windows import Window
        with rasterio.open(asset.path) as image:
            window = Window(*_box(asset, (image.height, image.width), box))
            bands = asset.bands or tuple(image.indexes)
            valid = (image.read_masks(bands, window=window) > 0).all(0, keepdims=True)
            if any(np.issubdtype(np.dtype(image.dtypes[b - 1]), np.floating) for b in bands):
                valid &= np.isfinite(image.read(bands, window=window)).all(0, keepdims=True)
        return torch.from_numpy(valid)


READERS = {"pillow": PillowReader(), "raster": RasterReader()}


def reader_for(asset):
    name = asset.reader
    if name == "auto":
        name = "raster" if asset.path.suffix.lower() in {".tif", ".tiff"} else "pillow"
    if name not in READERS:
        raise ValueError(f"Unknown asset reader {name!r}; register an AssetReader in READERS")
    return READERS[name]
