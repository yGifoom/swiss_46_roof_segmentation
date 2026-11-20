"""Construct segmentation, colorization and super-resolution datasets."""
import hashlib
import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .catalog import read_catalog, resolve_path
from .readers import reader_for
from .transforms import RandomCrop, SharedResize, build_transforms, resize, resize_valid, size_pair

MAX_PATCH_PIXELS = 4096 * 4096


def _check_read_size(size, box):
    h, w = size if box is None else (box[3], box[2])
    if h * w > MAX_PATCH_PIXELS:
        raise ValueError("A native-resolution read exceeds 4096x4096 pixels; use smaller patch_size or asset.window crops")


@dataclass
class DatasetConfig:
    catalog: str
    task: str
    input_source: str
    target_source: str | None = None
    mask_sources: list[str] = field(default_factory=list)  # preference order
    pairing: str = "paired"  # paired, self, unpaired
    size: int | list[int] = 256
    patch_size: int | list[int] | None = None  # input-native pixels; full crop if None
    encoding: str = "binary"  # segmentation only: binary or classes
    num_classes: int = 1
    label_maps: dict = field(default_factory=dict)  # per mask source, raw -> target
    allow_cross_year_masks: bool = False
    missing_sources: str = "skip"
    shared_transforms: list[dict] = field(default_factory=list)
    input_transforms: list[dict] = field(default_factory=list)
    target_transforms: list[dict] = field(default_factory=list)
    seed: int = 42
    modern_source: str = "modern"  # alias when importing native SWISSIMAGE JSONL
    automatic_masks: str = "automatic"

    def __post_init__(self):
        if isinstance(self.mask_sources, str):
            self.mask_sources = [self.mask_sources]
        if self.task not in {"segmentation", "colorization", "super_resolution"}:
            raise ValueError("task must be segmentation, colorization or super_resolution")
        if self.pairing not in {"paired", "self", "unpaired"}:
            raise ValueError("pairing must be paired, self or unpaired")
        if self.missing_sources not in {"skip", "error"}:
            raise ValueError("missing_sources must be skip or error")
        if self.task == "segmentation":
            if self.pairing != "paired" or not self.mask_sources:
                raise ValueError("Segmentation requires paired data and named mask_sources")
            if self.target_transforms:
                raise ValueError("Masks cannot receive image target_transforms; use shared geometry")
            if self.encoding not in {"binary", "classes"}:
                raise ValueError("encoding must be binary or classes")
            if self.encoding == "classes" and self.num_classes < 2:
                raise ValueError("Class masks require num_classes >= 2")
        elif self.pairing != "self" and not self.target_source:
            raise ValueError("Image targets require target_source, or pairing='self'")
        if self.pairing == "self" and self.target_source not in {None, self.input_source}:
            raise ValueError("Self-paired targets must use the input image source")
        self.size = size_pair(self.size)
        self.patch_size = size_pair(self.patch_size) if self.patch_size is not None else None


def load_dataset_config(config):
    if isinstance(config, DatasetConfig):
        return config
    root = Path.cwd()
    if isinstance(config, (str, Path)):
        path = Path(config).expanduser().resolve()
        root = path.parent
        config = json.loads(path.read_text())
    options = dict(config)
    options["catalog"] = str(resolve_path(options["catalog"], root))
    return DatasetConfig(**options)


def _mapped_box(box, source_size, target_size):
    if box is None:
        return None
    x, y, w, h = box
    sy, sx = target_size[0] / source_size[0], target_size[1] / source_size[1]
    x0, y0 = round(x * sx), round(y * sy)
    x1, y1 = round((x + w) * sx), round((y + h) * sy)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("Patch is smaller than a target pixel; increase patch_size")
    return x0, y0, x1 - x0, y1 - y0


def _valid(asset, box=None):
    reader = reader_for(asset)
    valid = reader.valid(asset, box)
    if asset.validity is not None:
        validity_asset = replace(asset, path=asset.validity, validity=None, bands=(1,), reader="auto")
        if reader_for(validity_asset).size(validity_asset) != reader.size(asset):
            raise ValueError(f"Validity mask dimensions differ from {asset.path}")
        values = reader_for(validity_asset).read(validity_asset, box)
        if not torch.isin(values, values.new_tensor([0, 1, 255])).all():
            raise ValueError("Validity masks must contain 0/1 or 0/255")
        valid &= values > 0
    return valid


def _labels(asset, box, mapping, encoding, num_classes):
    raw = reader_for(asset).read(asset, box)
    if raw.shape[0] != 1:
        raise ValueError("Roof masks must have a single band of class indices")
    valid = _valid(asset, box) & torch.isfinite(raw.float())
    for value in asset.ignore_values:
        valid &= raw != value
    if raw.is_floating_point() and (raw[valid] != raw[valid].round()).any():
        raise ValueError("Roof class indices must be integers")
    target = torch.zeros_like(raw, dtype=torch.long)
    mapping = {int(k): int(v) for k, v in mapping.items()} if mapping else {
        k: k for k in range(2 if encoding == "binary" else num_classes)}
    known = torch.zeros_like(valid)
    maximum = 1 if encoding == "binary" else num_classes - 1
    for source, destination in mapping.items():
        if not 0 <= destination <= maximum:
            raise ValueError("label_maps contains an out-of-range target class")
        selected = raw == source
        target[selected] = destination
        known |= selected
    if (valid & ~known).any():
        raise ValueError(f"Unmapped label values in {asset.path}; configure label_maps/ignore_values")
    return (target.float() if encoding == "binary" else target), valid


def _assert_aligned(scene, source, target):
    if source == target:
        return
    if source.bounds is not None and target.bounds is not None and source.crs and target.crs:
        same_bounds = len(source.bounds) == len(target.bounds) == 4 and all(
            abs(a - b) <= 1e-5 for a, b in zip(source.bounds, target.bounds))
        if source.crs != target.crs or not same_bounds:
            raise ValueError(f"Scene {scene.id}: paired assets need matching bounds and CRS; register/reproject them first")
    elif not scene.aligned:
        raise ValueError(f"Scene {scene.id}: declare aligned=true or supply matching bounds/CRS for paired assets")


class ExperimentDataset(Dataset):
    """Lazy task dataset, indexed by explicit scenes/splits rather than file order.

    Whole invalid assets are rejected via metadata before opening imagery. Other
    candidate patches are checked using validity/annotation data at construction.
    Integer image payloads are read only for retained samples at __getitem__.
    Call set_epoch() before training epochs; random choices are stable across
    worker counts and access order. Default DataLoader workers are not persistent.
    """

    def __init__(self, config, split="train"):
        self.config = config = load_dataset_config(config)
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be train, val or test")
        self.split, self.epoch = split, 0
        self.shared = build_transforms(config.shared_transforms, shared=True, training=split == "train")
        self.input_pipeline = build_transforms(config.input_transforms, training=split == "train")
        self.target_pipeline = build_transforms(config.target_transforms, training=split == "train")
        scenes = [s for s in read_catalog(config.catalog, config.modern_source, config.automatic_masks) if s.split == split]
        self.entries, self.targets = [], []
        self.stats = {"missing": 0, "invalid": 0, "samples": 0}
        if config.pairing == "unpaired":
            for scene in scenes:
                asset = scene.images.get(config.target_source)
                if asset is not None and asset.valid_pixels != 0:
                    _check_read_size(reader_for(asset).size(asset), None)
                    valid = resize_valid(_valid(asset), config.size)
                    for transform in self.target_pipeline:
                        valid = transform.validity(valid)
                    if valid.any():
                        self.targets.append((scene, asset))
            if not self.targets:
                raise ValueError(f"No valid target-domain images in split {split}")
        for scene in scenes:
            source = scene.images.get(config.input_source)
            if source is None:
                self.stats["missing"] += 1
                if config.missing_sources == "error":
                    raise ValueError(f"Scene {scene.id} is missing input source {config.input_source}")
                continue
            if source.valid_pixels == 0:
                self.stats["invalid"] += 1
                continue
            target, target_name = self._select_target(scene)
            if target is None and config.pairing != "unpaired":
                self.stats["missing"] += 1
                if config.missing_sources == "error":
                    raise ValueError(f"Scene {scene.id} is missing the requested input/target")
                continue
            if target is not None and target.valid_pixels == 0:
                self.stats["invalid"] += 1
                continue
            if target is not None:
                _assert_aligned(scene, source, target)
            source_size = reader_for(source).size(source)
            target_size = reader_for(target).size(target) if target is not None else source_size
            if config.patch_size is None:
                boxes = [None]
            else:
                h, w = config.patch_size
                boxes = ((x, y, w, h) for y in range(0, source_size[0] - h + 1, h)
                         for x in range(0, source_size[1] - w + 1, w))
            for box in boxes:
                target_box = _mapped_box(box, source_size, target_size)
                _check_read_size(source_size, box)
                if target is not None:
                    _check_read_size(target_size, target_box)
                # Check annotations before image validity; zero-count metadata
                # above skips even header access for wholly invalid assets.
                if config.task == "segmentation":
                    _, valid = _labels(target, target_box, config.label_maps.get(target_name, {}),
                                       config.encoding, config.num_classes)
                    valid = resize_valid(valid, config.size, "nearest")
                    if not valid.any():
                        self.stats["invalid"] += 1
                        continue
                elif target is not None:
                    valid = resize_valid(_valid(target, target_box), config.size)
                else:
                    valid = torch.ones(1, *config.size, dtype=torch.bool)
                input_valid = resize_valid(_valid(source, box), config.size)
                valid &= input_valid
                if not self._index_valid(input_valid, valid):
                    self.stats["invalid"] += 1
                    continue
                self.entries.append((scene, source, target, target_name, box, target_box))
        self.stats["samples"] = len(self.entries)
        if not self.entries:
            raise ValueError(f"No valid {config.task} samples in split {split}; counts: {self.stats}")

    def _index_valid(self, input_valid, valid):
        """Predict deterministic spatial validity without reading image payloads."""
        if not valid.any():
            return False
        # A valid-aware random crop chooses its own region per epoch. It must
        # preserve valid supervision at runtime rather than freezing one crop.
        if any(isinstance(transform, RandomCrop) for transform in self.shared):
            return True
        for transform in self.shared:
            if isinstance(transform, SharedResize):
                input_valid = resize_valid(input_valid, transform.size)
                valid = resize_valid(valid, transform.size, "nearest" if self.config.task == "segmentation" else "bilinear")
        for transform in self.input_pipeline:
            input_valid = transform.validity(input_valid)
        for transform in self.target_pipeline:
            valid = transform.validity(valid)
        if self.config.pairing != "unpaired":
            valid &= resize_valid(input_valid, valid.shape[-2:], "nearest")
        return bool(valid.any() and input_valid.any())

    def _select_target(self, scene):
        config = self.config
        if config.task == "segmentation":
            for name in config.mask_sources:
                asset = scene.masks.get(name)
                if asset is None or asset.valid_pixels == 0:
                    continue
                if asset.reference not in {None, config.input_source} and not config.allow_cross_year_masks:
                    raise ValueError(f"Mask {name} belongs to {asset.reference}, not {config.input_source}; cross-year weak supervision requires allow_cross_year_masks=true")
                return asset, name
            # Return a known-invalid asset so it is counted as invalid, not missing.
            for name in config.mask_sources:
                if name in scene.masks:
                    return scene.masks[name], name
            return None, ""
        if config.pairing == "self":
            return scene.images.get(config.input_source), config.input_source
        if config.pairing == "unpaired":
            return None, config.target_source
        return scene.images.get(config.target_source), config.target_source

    def __len__(self):
        return len(self.entries)

    def set_epoch(self, epoch):
        if type(epoch) is not int or epoch < 0:
            raise ValueError("epoch must be a nonnegative integer")
        self.epoch = epoch

    def __getitem__(self, index):
        config = self.config
        scene, source, target, target_name, box, target_box = self.entries[index]
        epoch = self.epoch if self.split == "train" else 0
        seed = f"{config.seed}:{epoch}:{self.split}:{scene.id}:{box}".encode()
        generator = torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(seed).digest()[:8], "little"))
        target_scene = scene
        paired = config.pairing != "unpaired"
        if not paired:
            target_scene, target = self.targets[int(torch.randint(len(self.targets), (), generator=generator))]
            target_box = None
        image = reader_for(source).read(source, box).float() / source.scale
        input_valid = _valid(source, box) & torch.isfinite(image).all(0, keepdim=True)
        image = image.masked_fill(~input_valid, 0)
        image, input_valid = resize(image, config.size), resize_valid(input_valid, config.size)
        segmentation = config.task == "segmentation"
        if segmentation:
            values, valid = _labels(target, target_box, config.label_maps.get(target_name, {}),
                                    config.encoding, config.num_classes)
            values, valid = resize(values, config.size, "nearest"), resize_valid(valid, config.size, "nearest")
        else:
            values = reader_for(target).read(target, target_box).float() / target.scale
            valid = _valid(target, target_box) & torch.isfinite(values).all(0, keepdim=True)
            values = values.masked_fill(~valid, 0)
            values, valid = resize(values, config.size), resize_valid(valid, config.size)
        if paired:
            valid &= input_valid
        sample = {"input": image, "target": values, "valid": valid, "input_valid": input_valid,
                  "_segmentation": segmentation, "_paired": paired}
        for transform in self.shared:
            sample = transform(sample, generator)
        for transform in self.input_pipeline:
            sample["input"], sample["input_valid"] = transform(sample["input"], sample["input_valid"], generator)
        for transform in self.target_pipeline:
            sample["target"], sample["valid"] = transform(sample["target"], sample["valid"], generator)
        if paired:
            sample["valid"] &= resize_valid(sample["input_valid"], sample["target"].shape[-2:], "nearest")
        if not sample["valid"].any() or not sample["input_valid"].any():
            raise ValueError(f"Transforms removed all usable pixels in {scene.id}; use a less destructive spatial pipeline")
        sample["input"] = sample["input"].masked_fill(~sample["input_valid"], 0).contiguous()
        sample["target"] = sample["target"].masked_fill(~sample["valid"], 0).contiguous()
        sample.pop("_segmentation")
        sample.pop("_paired")
        sample.update(id=f"{scene.id}:{box}", target_id=target_scene.id, input_source=config.input_source,
                      target_source=target_name, paired=paired, task=config.task)
        if segmentation:
            if config.encoding == "classes":
                sample["target"] = sample["target"][0].long()
            sample["image"], sample["mask"] = sample["input"], sample["target"]
        return sample


def build_dataset(config, split="train") -> ExperimentDataset:
    return ExperimentDataset(config, split)


def build_dataloader(config, split="train", batch_size=4, workers=0, seed=None, pin_memory=False):
    from ..data import make_loader
    dataset = build_dataset(config, split)
    return make_loader(dataset, batch_size, workers, shuffle=split == "train",
                       seed=dataset.config.seed if seed is None else seed, pin_memory=pin_memory)
