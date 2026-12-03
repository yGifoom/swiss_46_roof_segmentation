"""Unlabeled real 1946 tile dataset for unpaired domain-adaptive colorization."""
import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import Dataset

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
SKIP_DIR_NAMES = {"comparisons", "previews"}


def _load_gray_unit(path: Path) -> torch.Tensor:
    if path.suffix.lower() in {".tif", ".tiff"}:
        import rasterio
        with rasterio.open(path) as src:
            values = src.read().astype(np.float32)
        if values.max() > 1.0:
            values = values / 255.0
        tensor = torch.from_numpy(values)
        return tensor.mean(dim=0, keepdim=True).clamp(0.0, 1.0)
    with Image.open(path) as image:
        arr = np.array(image.convert("L"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr)[None].clamp(0.0, 1.0)


def _sample_gen(seed: int, epoch: int, split: str, index: int) -> torch.Generator:
    key = f"real1946:{seed}:{epoch if split == 'train' else 0}:{split}:{index}".encode()
    return torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))


class Real1946PatchDataset(Dataset):
    """Recursively loads real unlabeled 1946 tiles, aligns physical scale, and extracts crops.

    Applies deterministic per-epoch random crops/flips/rotations during training and
    centered crops during evaluation. Automatically retries away from blank survey borders.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        crop_size: int = 256,
        input_scale: float = 3.333,
        crops_per_tile: int = 8,
        training: bool = True,
        seed: int = 42,
        min_std: float = 0.01,
    ):
        self.root = Path(root).expanduser().resolve()
        if not self.root.exists():
            raise ValueError(f"Real 1946 directory does not exist: {self.root}")
        if self.root.is_file():
            self.paths = [self.root]
        else:
            self.paths = sorted(
                p for p in self.root.rglob("*")
                if p.is_file()
                and p.suffix.lower() in IMAGE_SUFFIXES
                and not (SKIP_DIR_NAMES & set(p.relative_to(self.root).parts[:-1]))
            )
        if not self.paths:
            raise ValueError(f"No supported 1946 imagery found under {self.root}")
        if crop_size < 16 or input_scale <= 0 or crops_per_tile < 1:
            raise ValueError("Invalid crop_size, input_scale or crops_per_tile")
        self.crop_size = int(crop_size)
        self.input_scale = float(input_scale)
        self.crops_per_tile = int(crops_per_tile) if training else 1
        self.training = bool(training)
        self.seed = int(seed)
        self.min_std = float(min_std)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.paths) * self.crops_per_tile

    def _extract_crop(self, path: Path, gen: torch.Generator) -> torch.Tensor:
        img = _load_gray_unit(path)  # [1, H, W]
        _, h, w = img.shape
        scaled_h = max(self.crop_size, int(round(h * self.input_scale)))
        scaled_w = max(self.crop_size, int(round(w * self.input_scale)))
        if (scaled_h, scaled_w) != (h, w):
            img = F.interpolate(img[None], size=(scaled_h, scaled_w), mode="bilinear", align_corners=False)[0].clamp(0.0, 1.0)
        if self.training:
            max_y = scaled_h - self.crop_size
            max_x = scaled_w - self.crop_size
            top = int(torch.randint(0, max_y + 1, (), generator=gen).item()) if max_y > 0 else 0
            left = int(torch.randint(0, max_x + 1, (), generator=gen).item()) if max_x > 0 else 0
            crop = img[:, top:top + self.crop_size, left:left + self.crop_size]
            if torch.rand((), generator=gen).item() < 0.5:
                crop = crop.flip(-1)
            if torch.rand((), generator=gen).item() < 0.5:
                crop = crop.flip(-2)
            turns = int(torch.randint(0, 4, (), generator=gen).item())
            if turns:
                crop = torch.rot90(crop, turns, (-2, -1))
            return crop.contiguous()
        top = (scaled_h - self.crop_size) // 2
        left = (scaled_w - self.crop_size) // 2
        return img[:, top:top + self.crop_size, left:left + self.crop_size].contiguous()

    def __getitem__(self, index: int) -> dict:
        gen = _sample_gen(self.seed, self.epoch, "train" if self.training else "val", index)
        base_tile = index % len(self.paths)
        chosen_path = self.paths[base_tile]
        crop = self._extract_crop(chosen_path, gen)
        if self.training and crop.std(unbiased=False).item() < self.min_std and len(self.paths) > 1:
            for attempt in range(4):
                alt_idx = (base_tile + attempt + 1) % len(self.paths)
                candidate = self._extract_crop(self.paths[alt_idx], gen)
                if candidate.std(unbiased=False).item() >= self.min_std:
                    crop = candidate
                    chosen_path = self.paths[alt_idx]
                    break
        return {
            "input": crop,
            "valid": torch.ones(1, self.crop_size, self.crop_size, dtype=torch.bool),
            "id": f"{chosen_path.stem}:{index}",
        }
