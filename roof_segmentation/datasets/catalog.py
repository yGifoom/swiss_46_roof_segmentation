"""Portable scene catalogs: imagery and independently named annotations."""
import json
import os
from dataclasses import dataclass, field
from pathlib import Path


def resolve_path(value, root):
    value = os.path.expandvars(str(value))
    if "$" in value:
        raise ValueError(f"Unresolved environment variable in path: {value}")
    path = Path(value).expanduser()
    return (root / path).resolve() if not path.is_absolute() else path.resolve()


@dataclass(frozen=True)
class Asset:
    path: Path
    validity: Path | None = None
    valid_pixels: int | None = None
    window: tuple[int, int, int, int] | None = None  # col, row, width, height
    bands: tuple[int, ...] | None = None
    scale: float = 255.0
    bounds: tuple[float, float, float, float] | None = None
    crs: str | None = None
    reference: str | None = None  # imagery source to which annotations belong
    ignore_values: tuple[int, ...] = (255,)
    reader: str = "auto"
    shape: tuple[int, int] | None = None  # optional (height, width) metadata to avoid redundant header opens

    @classmethod
    def parse(cls, value, root):
        data = {"path": value} if isinstance(value, str) else dict(value)
        data["path"] = resolve_path(data["path"], root)
        if data.get("validity"):
            data["validity"] = resolve_path(data["validity"], root)
        for name in ("window", "bands", "bounds", "ignore_values", "shape"):
            if data.get(name) is not None:
                data[name] = tuple(data[name])
        count = data.get("valid_pixels")
        if count is not None and (type(count) is not int or count < 0):
            raise ValueError("valid_pixels must be a nonnegative integer")
        if data.get("window") and (len(data["window"]) != 4 or
                                   any(type(v) is not int for v in data["window"]) or
                                   min(data["window"][:2]) < 0 or min(data["window"][2:]) <= 0):
            raise ValueError("Asset window must be nonnegative col,row and positive width,height")
        if data.get("shape") is not None and (len(data["shape"]) != 2 or
                                              any(type(v) is not int or v <= 0 for v in data["shape"])):
            raise ValueError("Asset shape must be positive (height, width)")
        if not 0 < data.get("scale", 255.0) < float("inf"):
            raise ValueError("Asset scale must be positive and finite")
        return cls(**data)


@dataclass(frozen=True)
class Scene:
    id: str
    split: str
    images: dict[str, Asset]
    masks: dict[str, Asset] = field(default_factory=dict)
    aligned: bool = False
    group: str | None = None


def read_catalog(path, modern_source="modern", automatic_masks="automatic") -> list[Scene]:
    """Read our JSON/JSONL schema or the supplied SWISSIMAGE manifest.jsonl.

    Native SWISSIMAGE validity describes labels, so it is attached to the roof
    asset only; image reconstruction does not inherit label-confidence exclusions.
    """
    path = Path(path).expanduser().resolve()
    if path.suffix.lower() == ".jsonl":
        with path.open() as handle:
            records = [json.loads(line) for line in handle if line.strip()]
    else:
        records = json.loads(path.read_text())
        if isinstance(records, dict):
            records = records["scenes"]
    if not isinstance(records, list) or not records:
        raise ValueError("Catalog must contain a nonempty list of scenes")
    scenes, seen, groups = [], set(), {}
    for record in records:
        if "image_path" in record:  # Delivered SWISSIMAGE 20,000 format.
            geo = {"bounds": record.get("bounds_lv95"), "crs": record.get("crs")}
            shape = (int(record["height"]), int(record["width"])) if "height" in record and "width" in record else None
            shape_meta = {"shape": shape} if shape is not None else {}
            valid_pixels = record.get("valid_pixels")
            if valid_pixels is None and shape is not None and "training_ignored_pixels" in record:
                valid_pixels = max(0, shape[0] * shape[1] - int(record["training_ignored_pixels"]))
            mask_entry = {
                "path": record.get("label_path") or record["training_label_path"],
                "valid_pixels": valid_pixels,
                "reference": modern_source,
                **geo,
                **shape_meta,
            }
            if record.get("validity_path"):
                mask_entry["validity"] = record["validity_path"]
            record = {"id": record["basename"], "split": record["split"], "aligned": True,
                      "images": {modern_source: {"path": record["image_path"], **geo, **shape_meta}},
                      "masks": {automatic_masks: mask_entry}}
        identifier = record["id"]
        split = record["split"]
        if identifier in seen:
            raise ValueError(f"Duplicate scene id: {identifier}")
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Scene {identifier}: split must be train, val or test")
        group = record.get("group")
        if group is not None and group in groups and groups[group] != split:
            raise ValueError(f"Group {group} crosses dataset splits")
        if group is not None:
            groups[group] = split
        scenes.append(Scene(identifier, split,
                            {k: Asset.parse(v, path.parent) for k, v in record["images"].items()},
                            {k: Asset.parse(v, path.parent) for k, v in record.get("masks", {}).items()},
                            record.get("aligned", False), group))
        seen.add(identifier)
    return scenes
