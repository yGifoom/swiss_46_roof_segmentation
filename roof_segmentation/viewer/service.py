"""On-demand, bounded imagery inspection with training-compatible transforms."""
import base64
import io
import json
import math
import random
import threading
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from ..datasets import DatasetConfig, read_catalog
from ..datasets.builder import MAX_PATCH_PIXELS, _valid
from ..datasets.pipeline import apply_pipeline, sample_generator
from ..datasets.readers import reader_for
from ..datasets.transforms import Normalize, build_transforms, resize, resize_valid, size_pair
from ..download import HttpClient

PUBLIC_SOURCES = {
    "2026": {"label": "2026 · modern RGB", "layer": "ch.swisstopo.swissimage", "logical": "modern",
             "detail": "Latest SWISSIMAGE map service; acquisition dates vary by location."},
    "1946": {"label": "1946 · historical", "layer": "ch.swisstopo.swissimage-product_1946", "logical": "1946",
             "detail": "Historical grayscale orthoimagery, native ground resolution 1 m."},
}

# LV95 coordinates. Preset footprints remain editable in the UI.
PRESETS = [
    {"id": "cathedral", "label": "Lausanne · Cathedral", "detail": "Historic centre / La Cité", "center": [2538363.36, 1152684.20],
     "source": "https://www.vitrosearch.ch/en/buildings/2262092"},
    {"id": "palud", "label": "Lausanne · La Palud", "detail": "Old town / Hôtel de Ville", "center": [2538172.86, 1152590.55],
     "source": "https://www.lausanne-tourisme.ch/fr/decouvrir/place-de-la-palud/"},
    {"id": "saint_sulpice", "label": "Saint-Sulpice · Pier", "detail": "CGN landing / lakeshore", "center": [2532690.0, 1151155.0],
     "source": "https://www.cgn.ch/fr/debarcadere-saint-sulpice"},
    {"id": "ecublens", "label": "Ecublens · Le Motty", "detail": "Village centre / church", "center": [2532743.54, 1153139.13],
     "source": "https://www.openstreetmap.org/way/37064452"},
    {"id": "invalid", "label": "Invalid pixels", "detail": "A real supervision mask", "requires_catalog": True},
    {"id": "random", "label": "Random patch", "detail": "Sample another scene"},
]


@dataclass
class Patch:
    image: torch.Tensor
    valid: torch.Tensor
    detail: str


def encode_png(values):
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu()
        if values.shape[0] == 1:
            values = values[0]
        else:
            values = values[:3].permute(1, 2, 0)
        values = (values.clamp(0, 1).numpy() * 255).round().astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(values).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def invalid_overlay(valid):
    invalid = ~valid[0].bool().cpu().numpy()
    rgba = np.zeros((*invalid.shape, 4), dtype=np.uint8)
    rgba[invalid] = [244, 63, 94, 125]
    return encode_png(rgba)


def label_overlay(labels, valid):
    labels = labels[0].cpu().numpy()
    valid = valid[0].bool().cpu().numpy()
    rgba = np.zeros((*labels.shape, 4), dtype=np.uint8)
    rgba[(labels > 0) & valid] = [34, 211, 238, 135]
    if (labels == 2).any():
        rgba[(labels == 1) & valid] = [251, 191, 36, 190]
    return encode_png(rgba)


def display_values(image, transforms):
    """Undo trailing normalizations for display without altering model tensors."""
    image = image.detach().clone()
    for transform in reversed(transforms):
        if not isinstance(transform, Normalize):
            break
        image = image * transform.std + transform.mean
    return image.clamp(0, 1)


class WMSProvider:
    """Only fixed public layers; memory cache is byte-bounded and never persisted."""

    def __init__(self, enabled=True, cache_bytes=32 * 1024 * 1024):
        self.enabled, self.limit = enabled, cache_bytes
        self.cache = OrderedDict()
        self.bytes = self.requests = self.hits = 0
        self.lock = threading.Lock()
        self.client = HttpClient(requests_per_second=1, retries=2, timeout=20)

    def stats(self):
        return {"requests": self.requests, "cache_hits": self.hits, "cache_bytes": self.bytes}

    def fetch(self, source, bounds, size):
        if not self.enabled:
            raise ValueError("Public imagery is disabled (--offline); select a local catalog source")
        if source not in PUBLIC_SOURCES:
            raise ValueError("Unknown public imagery source")
        key = (source, tuple(bounds), tuple(size))
        with self.lock:
            if key in self.cache:
                payload = self.cache.pop(key)
                self.cache[key] = payload
                self.hits += 1
            else:
                params = {"SERVICE": "WMS", "VERSION": "1.3.0", "REQUEST": "GetMap",
                          "LAYERS": PUBLIC_SOURCES[source]["layer"], "STYLES": "default", "CRS": "EPSG:2056",
                          "BBOX": ",".join(f"{v:.6f}" for v in bounds), "WIDTH": size[1], "HEIGHT": size[0],
                          "FORMAT": "image/png", "TRANSPARENT": "TRUE"}

                def consume(response):
                    self.requests += 1
                    payload = response.read(8 * 1024 * 1024 + 1)
                    if len(payload) > 8 * 1024 * 1024:
                        raise ValueError("Map response exceeds 8 MiB")
                    if response.headers.get_content_type() not in {"image/png", "image/jpeg"}:
                        raise ValueError("The map service returned no image for this layer/location")
                    return payload

                payload = self.client.get("https://wms.geo.admin.ch/?" + urlencode(params), consume)
                if len(payload) <= self.limit:
                    while self.cache and self.bytes + len(payload) > self.limit:
                        _, removed = self.cache.popitem(last=False)
                        self.bytes -= len(removed)
                    self.cache[key] = payload
                    self.bytes += len(payload)
        with Image.open(io.BytesIO(payload)) as image:
            if image.size != (size[1], size[0]):
                raise ValueError("Map response dimensions do not match the requested patch")
            rgba = np.array(image.convert("RGBA"), copy=True)
        values = torch.from_numpy(rgba[..., :3]).permute(2, 0, 1).float() / 255
        valid = torch.from_numpy(rgba[..., 3] > 0)[None]
        return Patch(values, valid, PUBLIC_SOURCES[source]["detail"])


def _geo_bounds(asset):
    if asset.bounds is None:
        return None
    if asset.crs not in {"EPSG:2056", "epsg:2056"}:
        raise ValueError("Catalog viewer needs EPSG:2056 bounds for geographic comparison")
    bounds = tuple(float(v) for v in asset.bounds)
    if len(bounds) != 4 or not all(math.isfinite(v) for v in bounds) or bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
        raise ValueError("Invalid asset bounds")
    return bounds


def _sample_asset(asset, bounds, size, labels=False):
    """Read only the native window covering the requested LV95 rectangle."""
    reader = reader_for(asset)
    height, width = reader.size(asset)
    asset_bounds = _geo_bounds(asset)
    box = None
    if bounds is not None:
        if asset_bounds is None:
            raise ValueError("This catalog asset has no geographic bounds")
        a, b = asset_bounds, bounds
        if b[0] < a[0] - 1e-5 or b[1] < a[1] - 1e-5 or b[2] > a[2] + 1e-5 or b[3] > a[3] + 1e-5:
            raise ValueError("The local asset does not cover this complete footprint")
        x0 = max(0, math.floor((b[0] - a[0]) / (a[2] - a[0]) * width))
        y0 = max(0, math.floor((a[3] - b[3]) / (a[3] - a[1]) * height))
        x1 = min(width, math.ceil((b[2] - a[0]) / (a[2] - a[0]) * width))
        y1 = min(height, math.ceil((a[3] - b[1]) / (a[3] - a[1]) * height))
        box = (x0, y0, x1 - x0, y1 - y0)
        if all(abs(a - b) < 1e-6 for a, b in zip(asset_bounds, bounds)):
            box = None  # Identical to the training reader + antialiased resize.
    native_h, native_w = (height, width) if box is None else (box[3], box[2])
    if native_h * native_w > MAX_PATCH_PIXELS:
        raise ValueError("Local preview exceeds the native read limit; catalog a smaller asset.window")
    raw = reader.read(asset, box).float()
    valid = _valid(asset, box) & torch.isfinite(raw).all(0, keepdim=True)
    raw = raw.masked_fill(~valid, 0)
    if box is not None:
        a, b = asset_bounds, bounds
        # Pixel-centre grid sampling preserves the requested physical extent,
        # including fractional source-pixel boundaries between different years.
        xs = b[0] + (torch.arange(size[1]).float() + 0.5) * (b[2] - b[0]) / size[1]
        ys = b[3] - (torch.arange(size[0]).float() + 0.5) * (b[3] - b[1]) / size[0]
        xs = 2 * (((xs - a[0]) / (a[2] - a[0]) * width - box[0]) / native_w) - 1
        ys = 2 * (((a[3] - ys) / (a[3] - a[1]) * height - box[1]) / native_h) - 1
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        grid = torch.stack((gx, gy), -1)[None]
        mode = "nearest" if labels else "bilinear"
        raw = F.grid_sample(raw[None], grid, mode=mode, padding_mode="border", align_corners=False)[0]
        valid = F.grid_sample(valid.float()[None], grid, mode=mode, padding_mode="border", align_corners=False)[0] >= 1 - 1e-6
    else:
        raw = resize(raw, size, "nearest" if labels else "bilinear")
        valid = resize_valid(valid, size, "nearest" if labels else "bilinear")
    return raw if labels else raw / asset.scale, valid


class ViewerService:
    def __init__(self, catalog=None, provider=None):
        self.catalog = str(Path(catalog).expanduser().resolve()) if catalog else None
        self.scenes = read_catalog(self.catalog) if self.catalog else []
        self.provider = provider or WMSProvider()
        self.render_lock = threading.Lock()
        self.by_id = {scene.id: scene for scene in self.scenes}

    def sources(self):
        sources = [{"id": key, "label": value["label"], "logical": value["logical"],
                    "kind": "public", "enabled": self.provider.enabled} for key, value in PUBLIC_SOURCES.items()]
        for name in sorted({name for scene in self.scenes for name in scene.images}):
            if name in {"modern", "2026", "1946"}:
                label = "1946" if name == "1946" else "2026"
                sources.append({"id": f"catalog:{name}", "label": f"{label} · local catalog ({name})",
                                "logical": name, "kind": "catalog", "enabled": True})
        return sources

    def state(self):
        return {"sources": self.sources(), "presets": PRESETS, "catalog": self.catalog,
                "scene_count": len(self.scenes), "mask_sources": sorted({n for s in self.scenes for n in s.masks}),
                "default_recipe": {"catalog": self.catalog or "data/catalog.json", "task": "colorization",
                    "input_source": "modern", "pairing": "self", "size": 512, "seed": 42,
                    "shared_transforms": [], "input_transforms": [{"name": "grayscale"},
                        {"name": "downscale", "factor": 2, "restore_size": True},
                        {"name": "gaussian_noise", "std": 0.015}], "target_transforms": []}}

    def recipe(self, value, training=True):
        if not isinstance(value, dict):
            raise ValueError("Recipe must be a JSON object")
        config = DatasetConfig(**value)
        if max(config.size) > 1024:
            raise ValueError("Viewer preview size is limited to 1024 pixels per side")
        if type(config.seed) is not int or not 0 <= config.seed <= 2147483647:
            raise ValueError("Viewer seed must be an integer from 0 to 2147483647")
        for specifications in (config.shared_transforms, config.input_transforms, config.target_transforms):
            if len(specifications) > 24:
                raise ValueError("Limit each transform pipeline to 24 operations")
            for specification in specifications:
                if "size" in specification and max(size_pair(specification["size"])) > 1024:
                    raise ValueError("Transform sizes are limited to 1024 pixels per side in the viewer")
        shared = build_transforms(config.shared_transforms, shared=True, training=training)
        inputs = build_transforms(config.input_transforms, training=training)
        targets = build_transforms(config.target_transforms, training=training)
        return config, shared, inputs, targets

    def _resolve(self, request, source):
        location = request.get("location", "cathedral")
        rng = random.Random(int(request.get("location_seed", 0)))
        local_name = source.removeprefix("catalog:") if source.startswith("catalog:") else None
        candidates = [s for s in self.scenes if local_name is None or local_name in s.images]
        if location in {"invalid", "random"} and candidates:
            if location == "random" and len(candidates) > 1:
                candidates = [s for s in candidates if s.id != request.get("exclude_scene_id")]
            if location == "invalid":
                candidates = [s for s in candidates if any(a.validity is not None and a.valid_pixels != 0 for a in s.masks.values())]
                if not candidates:
                    raise ValueError("Catalog has no potentially partially invalid supervision masks")
                rng.shuffle(candidates)
                # Inspect at most eight mask files; never scan the image collection.
                chosen = None
                best_balance = float("inf")
                for scene in candidates[:8]:
                    for mask in scene.masks.values():
                        if mask.validity is not None:
                            _, valid = _sample_asset(mask, _geo_bounds(mask), (256, 256), labels=True)
                            fraction = float(valid.float().mean())
                            if 0 < fraction < 1 and abs(fraction - 0.5) < best_balance:
                                chosen = scene
                                best_balance = abs(fraction - 0.5)
                            break
                if chosen is None:
                    raise ValueError("No partially invalid mask found in the bounded sample; select another catalog")
                candidates = [chosen]
            scene = rng.choice(candidates)
            asset = scene.images[local_name] if local_name else next(iter(scene.images.values()))
            return scene, _geo_bounds(asset), scene.id, 0.0
        if location == "invalid":
            raise ValueError("Connect a local catalog to inspect real invalid-label bits")
        presets = {p["id"]: p for p in PRESETS if "center" in p}
        if location == "random":
            center = (rng.uniform(2532500, 2538500), rng.uniform(1151700, 1153600))
            label = "Random Lausanne-area footprint"
        elif location == "custom":
            center = request.get("center", [])
            if len(center) != 2 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in center):
                raise ValueError("Custom centre needs two finite LV95 coordinates")
            if not 2400000 < center[0] < 2900000 or not 1000000 < center[1] < 1400000:
                raise ValueError("Custom centre must use Swiss LV95 metres (EPSG:2056)")
            label = "Custom LV95 footprint"
        elif location in presets:
            center, label = presets[location]["center"], presets[location]["label"]
        else:
            raise ValueError("Unknown location preset")
        span = float(request.get("span_m", 256))
        if not math.isfinite(span) or not 32 <= span <= 2048:
            raise ValueError("Footprint width must be between 32 and 2048 metres")
        bounds = (center[0] - span / 2, center[1] - span / 2, center[0] + span / 2, center[1] + span / 2)
        if local_name:
            located = [(s, _geo_bounds(s.images[local_name])) for s in candidates]
            located = [(s, b) for s, b in located if b is not None]
            covering = [(s, b) for s, b in located if b[0] <= center[0] <= b[2] and b[1] <= center[1] <= b[3]]
            if not covering and not request.get("allow_nearest", False):
                raise ValueError("No catalog crop covers this point. Enable 'Nearest crop' to inspect the closest available scene.")
            pool = covering or located
            if not pool:
                raise ValueError("Catalog sources have no EPSG:2056 bounds for geographic selection")
            scene, bounds = min(pool, key=lambda item: ((item[1][0] + item[1][2]) / 2 - center[0])**2 + ((item[1][1] + item[1][3]) / 2 - center[1])**2)
            distance = math.hypot((bounds[0] + bounds[2]) / 2 - center[0], (bounds[1] + bounds[3]) / 2 - center[1])
            return scene, bounds, label, distance
        return None, bounds, label, 0.0

    def _patch(self, source, scene, bounds, size):
        if source in PUBLIC_SOURCES:
            if bounds is None:
                raise ValueError("This scene has no geographic bounds for public-image comparison")
            return self.provider.fetch(source, bounds, size)
        name = source.removeprefix("catalog:")
        if scene is None or name not in scene.images:
            matching = [s for s in self.scenes if name in s.images and _geo_bounds(s.images[name]) is not None
                        and bounds is not None and all(abs(a - b) < 1e-5 for a, b in zip(_geo_bounds(s.images[name]), bounds))]
            if not matching:
                raise ValueError("No local image from this source covers the same footprint")
            scene = matching[0]
        values, valid = _sample_asset(scene.images[name], bounds, size)
        return Patch(values, valid, f"Local catalog · {scene.id} · split {scene.split}")

    @torch.no_grad()
    def preview(self, request):
        with self.render_lock:
            return self._preview(request)

    def _annotation(self, scene, source, bounds, config, preferred):
        """Look up real labels at this exact footprint, including public views."""
        logical = PUBLIC_SOURCES[source]["logical"] if source in PUBLIC_SOURCES else source.removeprefix("catalog:")
        canonical = lambda name: "modern" if name in {"modern", "2026"} else name
        for candidate in ([scene] if scene is not None and source.startswith("catalog:") else self.scenes):
            names = [preferred] if preferred else config.mask_sources or list(candidate.masks)
            for name in names:
                mask = candidate.masks.get(name)
                if mask is None:
                    continue
                if mask.reference and canonical(mask.reference) != canonical(logical) and not config.allow_cross_year_masks:
                    continue
                if bounds is not None:
                    area = _geo_bounds(mask)
                    if area is None or not (area[0] <= bounds[0] + 1e-5 and area[1] <= bounds[1] + 1e-5
                                             and area[2] >= bounds[2] - 1e-5 and area[3] >= bounds[3] - 1e-5):
                        continue
                return candidate, name, mask
        return None

    def _preview(self, request):
        split = request.get("split", "train")
        epoch = request.get("epoch", 0)
        if split not in {"train", "val", "test"} or type(epoch) is not int or not 0 <= epoch <= 1000000:
            raise ValueError("Select a valid split and a nonnegative epoch <= 1000000")
        config, shared, inputs, targets = self.recipe(request["recipe"], training=split == "train")
        known = {s["id"] for s in self.sources() if s["enabled"]}
        source, reference = request.get("source", "2026"), request.get("reference", "1946")
        if source not in known or reference not in known | {"none"}:
            raise ValueError("Select an available starting/reference dataset")
        scene, bounds, label, distance = self._resolve(request, source)
        original = self._patch(source, scene, bounds, config.size)
        reference_error = None
        if reference == "none":
            other = Patch(original.image.clone(), original.valid.clone(), "Clean starting image")
        else:
            try:
                other = self._patch(reference, scene, bounds, config.size)
            except (OSError, ValueError) as error:
                reference_error = str(error)
                other = Patch(original.image.clone(), original.valid.clone(), "Reference unavailable")
        sample = {"input": original.image.clone(), "target": other.image.clone(),
                  "input_valid": original.valid.clone(), "valid": original.valid & other.valid,
                  "_segmentation": False, "_paired": True, "spatial_masks": {}}
        mask_name, supervision = None, None
        annotation = self._annotation(scene, source, bounds, config, request.get("mask_source"))
        mask_status = "No connected annotation catalog. Public map imagery does not include roof masks."
        if self.scenes:
            mask_status = "No matching roof mask covers this entire footprint in the connected catalog. Try a smaller footprint or a local catalog patch."
        if annotation:
            mask_scene, mask_name, mask = annotation
            values, supervision = _sample_asset(mask, bounds, config.size, labels=True)
            for ignored in mask.ignore_values:
                supervision &= values != ignored
            sample["spatial_masks"] = {"labels": values, "supervision": supervision}
            mask_status = f"Roof annotations: {mask_name} · scene {mask_scene.id} · reference {mask.reference or 'unspecified'}."
            if config.task == "segmentation" and supervision.any():
                sample["valid"] = original.valid & supervision
        generator = sample_generator(config.seed, epoch, split, scene.id if scene else label)
        sample = apply_pipeline(sample, shared, inputs, targets, generator)
        sample["input"] = sample["input"].masked_fill(~sample["input_valid"], 0)
        if max(sample["input"].shape[-2:]) > 1024:
            raise ValueError("Transformed image exceeds preview bounds")
        masks = sample["spatial_masks"]
        overlays = {"original_invalid": invalid_overlay(supervision if supervision is not None else original.valid),
                    "transformed_invalid": invalid_overlay(masks.get("supervision", sample["input_valid"]))}
        if "labels" in masks:
            overlays["classes"] = label_overlay(masks["labels"], masks["supervision"])
        reference_view = display_values(sample["target"], targets)
        transformed = display_values(sample["input"], inputs)
        return {"original": encode_png(original.image), "transformed": encode_png(transformed),
                "reference": None if reference_error else encode_png(reference_view), "reference_error": reference_error,
                "overlays": overlays, "recipe": asdict(config),
                "metadata": {"location": label, "scene_id": scene.id if scene else None, "bounds": bounds,
                    "crs": "EPSG:2056", "nearest_distance_m": round(distance, 2), "source_detail": original.detail,
                    "reference_detail": other.detail, "input_shape": list(sample["input"].shape),
                    "reference_shape": list(sample["target"].shape), "mask_source": mask_name,
                    "mask_status": mask_status, "has_roof_mask": annotation is not None,
                    "valid_fraction": float(supervision.float().mean()) if supervision is not None else None,
                    "validity_kind": "Roof supervision" if supervision is not None else "Image coverage only; no roof-validity mask",
                    "tensor_range": [float(sample["input"].min()), float(sample["input"].max())],
                    "network": self.provider.stats()}}
