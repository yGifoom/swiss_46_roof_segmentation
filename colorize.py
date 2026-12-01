"""Run a trained colorization checkpoint on 1946 images, folders, or scene catalogs.

Examples:
  # Single 1946 image
  python colorize.py --checkpoint runs/color-unet/best.pt --input data/1946.png --output out/1946_rgb.png

  # Directory of 1946 images with side-by-side comparison panels
  python colorize.py --checkpoint runs/color-unet/best.pt --input data/1946_patches/ --output out/colorized/ --save-comparison

  # Scene catalog -> writes colorized PNGs and a new catalog ready for train.py
  python colorize.py --checkpoint runs/color-unet/best.pt --catalog data/manual_annotations/catalog.json \\
    --source 1946 --output out/colorized_1946/ --output-catalog out/catalog_1946_colorized.json
"""
from os import environ
environ["CUDA_VISIBLE_DEVICES"] = "0,1,2"  # GPU 3 is always off limits

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from roof_segmentation.colorization import ColorizationAdapter, build_colorizer, save_preview_grid
from roof_segmentation.datasets.catalog import read_catalog
from roof_segmentation.datasets.readers import reader_for

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def _feather_window(height: int, width: int, device: torch.device) -> torch.Tensor:
    """2D strictly positive raised-cosine blend window for seamless overlapping tile stitching."""
    def axis_weights(length: int) -> torch.Tensor:
        if length <= 1:
            return torch.ones(1, device=device)
        t = torch.linspace(0.0, 1.0, length, device=device)
        return 0.5 - 0.5 * torch.cos(2.0 * torch.pi * t) + 1e-3

    wy = axis_weights(height)[:, None]
    wx = axis_weights(width)[None, :]
    return (wy * wx)[None, None]  # [1, 1, H, W]


def _tile_positions(total: int, tile: int, stride: int) -> list[int]:
    if total <= tile:
        return [0]
    positions = list(range(0, total - tile, stride))
    if not positions or positions[-1] != total - tile:
        positions.append(total - tile)
    return positions


def _resize_chw(image: torch.Tensor, height: int, width: int) -> torch.Tensor:
    if image.shape[-2:] == (height, width):
        return image
    return F.interpolate(image[None].float(), size=(height, width), mode="bilinear", align_corners=False)[0].clamp(0.0, 1.0)


def _align_luminance(image: torch.Tensor, gamma: float = 1.0,
                     target_mean: float | None = None, target_std: float | None = None) -> torch.Tensor:
    """Adjust 1946 scan exposure/contrast on the full image before tiled inference."""
    out = image.float().clamp(0.0, 1.0)
    if gamma != 1.0:
        out = out.pow(gamma)
    if target_mean is not None or target_std is not None:
        mean = out.mean()
        std = out.std(unbiased=False).clamp(min=1e-5)
        new_mean = mean if target_mean is None else float(target_mean)
        new_std = std if target_std is None else float(target_std)
        out = ((out - mean) / std * new_std + new_mean).clamp(0.0, 1.0)
    return out


@torch.no_grad()
def colorize_tensor(
    image_unit: torch.Tensor,
    generator: torch.nn.Module,
    adapter: ColorizationAdapter,
    device: torch.device,
    tile_size: int | None = None,
    overlap: int = 64,
    input_scale: float = 1.0,
    match_input_size: bool = False,
    gamma: float = 1.0,
    target_mean: float | None = None,
    target_std: float | None = None,
) -> torch.Tensor:
    """Colorize a single CHW float tensor in [0, 1], with optional tone/scale matching and seamless tiling."""
    if image_unit.ndim != 3:
        raise ValueError(f"Expected CHW tensor, got shape {tuple(image_unit.shape)}")
    if input_scale <= 0 or not np.isfinite(input_scale):
        raise ValueError("input_scale must be positive and finite")
    if gamma <= 0 or not np.isfinite(gamma):
        raise ValueError("gamma must be positive and finite")
    orig_h, orig_w = image_unit.shape[-2:]
    image_unit = _align_luminance(image_unit, gamma=gamma, target_mean=target_mean, target_std=target_std)
    if input_scale != 1.0:
        scaled_h = max(1, int(round(orig_h * input_scale)))
        scaled_w = max(1, int(round(orig_w * input_scale)))
        image_unit = _resize_chw(image_unit, scaled_h, scaled_w)

    _, height, width = image_unit.shape
    if tile_size is None or (height <= tile_size and width <= tile_size):
        batch = image_unit[None].to(device)
        model_in, L_norm, _ = adapter.prepare_input(batch)
        pred_space = generator(model_in)
        result = adapter.decode_to_rgb(pred_space, L_norm)[0].cpu()
    else:
        if overlap >= tile_size:
            raise ValueError("overlap must be smaller than tile_size")
        stride = tile_size - overlap
        eff_h = min(tile_size, height)
        eff_w = min(tile_size, width)
        ys = _tile_positions(height, eff_h, stride)
        xs = _tile_positions(width, eff_w, stride)

        accum = torch.zeros((3, height, width), dtype=torch.float32, device=device)
        weights = torch.zeros((1, height, width), dtype=torch.float32, device=device)
        window = _feather_window(eff_h, eff_w, device)[0]

        for y in ys:
            for x in xs:
                patch = image_unit[:, y:y + eff_h, x:x + eff_w][None].to(device)
                model_in, L_norm, _ = adapter.prepare_input(patch)
                pred_space = generator(model_in)
                rgb = adapter.decode_to_rgb(pred_space, L_norm)[0]
                accum[:, y:y + eff_h, x:x + eff_w] += rgb * window
                weights[:, y:y + eff_h, x:x + eff_w] += window
        result = (accum / weights.clamp(min=1e-6)).clamp(0.0, 1.0).cpu()

    if match_input_size and result.shape[-2:] != (orig_h, orig_w):
        result = _resize_chw(result, orig_h, orig_w)
    return result


def _load_image_unit(path: Path) -> torch.Tensor:
    if path.suffix.lower() in {".tif", ".tiff"}:
        import rasterio
        with rasterio.open(path) as src:
            values = src.read()
        tensor = torch.from_numpy(values.astype(np.float32))
        if tensor.max() > 1.0:
            tensor = tensor / 255.0
        return tensor[:3].clamp(0.0, 1.0)
    with Image.open(path) as image:
        arr = np.array(image)
    if arr.ndim == 2:
        arr = arr[None]
    else:
        arr = arr[..., :3].transpose(2, 0, 1)
    return torch.from_numpy(arr.astype(np.float32) / 255.0).clamp(0.0, 1.0)


def _save_rgb_png(path: Path, rgb: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = (rgb.clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    Image.fromarray(arr).save(path, format="PNG")


def load_colorizer_checkpoint(checkpoint_path: Path, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    adapter = ColorizationAdapter(
        color_space=config["color_space"],
        predict_luminance=bool(config.get("predict_luminance", False)),
        in_channels=int(config["in_channels"]),
    )
    model_kwargs = dict(config["model"].get("kwargs", {}))
    if "pretrained" in model_kwargs:
        model_kwargs["pretrained"] = False  # Avoid downloading weights when loading our checkpoint.
    generator = build_colorizer(
        config["model"]["name"],
        in_channels=adapter.in_channels,
        out_channels=adapter.out_channels,
        **model_kwargs,
    )
    generator.load_state_dict(checkpoint["generator"])
    generator.to(device).eval()
    return generator, adapter, config


def main():
    parser = argparse.ArgumentParser(description="Apply a trained colorizer to 1946 imagery or catalogs")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to trained colorizer .pt checkpoint")
    parser.add_argument("--input", type=Path, help="Input image file or directory of images")
    parser.add_argument("--catalog", type=Path, help="Scene catalog JSON/JSONL to colorize")
    parser.add_argument("--source", default="1946", help="Image source key in --catalog (default: 1946)")
    parser.add_argument("--target-source", help="New image source key in exported catalog (default: <source>_colorized)")
    parser.add_argument("--output", type=Path, required=True, help="Output file (for single image) or directory")
    parser.add_argument("--output-catalog", type=Path, help="Path to write updated catalog JSON (catalog mode)")
    parser.add_argument("--tile-size", type=int, default=256, help="Tile size for seamless sliding-window inference (0 disables tiling)")
    parser.add_argument("--overlap", type=int, default=64, help="Overlap in pixels between adjacent tiles")
    parser.add_argument("--input-scale", type=float, default=1.0,
                        help="Upscale input before inference to match training metres/pixel (e.g. 3.333 for 1.0 m/px 1946 -> 0.30 m/px)")
    parser.add_argument("--match-input-size", action="store_true",
                        help="Resize colorized output back to original input pixel dimensions after --input-scale")
    parser.add_argument("--gamma", type=float, default=1.0,
                        help="Optional gamma tone adjustment before colorization (>1 darkens overexposed 1946 scans)")
    parser.add_argument("--target-mean", type=float,
                        help="Optional target luminance mean in [0,1] (e.g. 0.45 to match modern SWISSIMAGE exposure)")
    parser.add_argument("--target-std", type=float,
                        help="Optional target luminance std in [0,1] (e.g. 0.18 to match modern SWISSIMAGE contrast)")
    parser.add_argument("--recursive", action="store_true",
                        help="Search --input directory recursively (e.g. download_tiles.py tiles/ tree) with unique relative names")
    parser.add_argument("--save-comparison", action="store_true", help="Also save side-by-side [Gray | Colorized] PNGs")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    args = parser.parse_args()

    if bool(args.input) == bool(args.catalog):
        parser.error("Specify exactly one of --input or --catalog")
    if args.tile_size < 0 or (args.tile_size > 0 and args.overlap >= args.tile_size):
        parser.error("tile-size must be >= 0 and overlap must be < tile-size")
    if not np.isfinite(args.input_scale) or args.input_scale <= 0:
        parser.error("input-scale must be positive and finite")
    if not np.isfinite(args.gamma) or args.gamma <= 0:
        parser.error("gamma must be positive and finite")
    if args.target_mean is not None and not 0.0 < args.target_mean < 1.0:
        parser.error("target-mean must lie in (0, 1)")
    if args.target_std is not None and not 0.0 < args.target_std < 1.0:
        parser.error("target-std must lie in (0, 1)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    generator, adapter, _ = load_colorizer_checkpoint(args.checkpoint, device)
    tile_size = args.tile_size or None
    infer_kwargs = dict(
        tile_size=tile_size, overlap=args.overlap, input_scale=args.input_scale,
        match_input_size=args.match_input_size, gamma=args.gamma,
        target_mean=args.target_mean, target_std=args.target_std,
    )

    if args.input:
        source_path = args.input.expanduser().resolve()
        if source_path.is_file():
            img = _load_image_unit(source_path)
            rgb = colorize_tensor(img, generator, adapter, device, **infer_kwargs)
            out_file = args.output / f"{source_path.stem}_colorized.png" if args.output.is_dir() else args.output
            _save_rgb_png(out_file, rgb)
            if args.save_comparison:
                cmp_in = _resize_chw(img, rgb.shape[1], rgb.shape[2])
                save_preview_grid(out_file.with_name(out_file.stem + "_compare.png"), [cmp_in], [rgb])
            print(f"Saved colorized image to {out_file}")
            return

        iterator = source_path.rglob("*") if args.recursive else source_path.iterdir()
        files = sorted(p for p in iterator if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
        if not files:
            parser.error(f"No supported images found in {source_path}")
        args.output.mkdir(parents=True, exist_ok=True)
        for path in files:
            img = _load_image_unit(path)
            rgb = colorize_tensor(img, generator, adapter, device, **infer_kwargs)
            stem = "_".join(path.relative_to(source_path).with_suffix("").parts) if args.recursive else path.stem
            out_file = args.output / f"{stem}.png"
            _save_rgb_png(out_file, rgb)
            if args.save_comparison:
                cmp_in = _resize_chw(img, rgb.shape[1], rgb.shape[2])
                save_preview_grid(args.output / "comparisons" / f"{stem}_compare.png", [cmp_in], [rgb])
        print(f"Colorized {len(files)} images into {args.output}")
        return

    # Catalog mode: colorize every scene containing args.source and emit an updated catalog JSON.
    scenes = read_catalog(args.catalog)
    target_key = args.target_source or f"{args.source}_colorized"
    args.output.mkdir(parents=True, exist_ok=True)
    exported_scenes = []
    processed = 0
    for scene in scenes:
        row = json.loads(json.dumps(asdict(scene), default=str))
        asset = scene.images.get(args.source)
        if asset is not None:
            raw = reader_for(asset).read(asset).float() / asset.scale
            img = raw.clamp(0.0, 1.0)
            rgb = colorize_tensor(img, generator, adapter, device, **infer_kwargs)
            out_file = (args.output / f"{scene.id}.png").resolve()
            _save_rgb_png(out_file, rgb)
            if args.save_comparison:
                cmp_in = _resize_chw(img, rgb.shape[1], rgb.shape[2])
                save_preview_grid(args.output / "comparisons" / f"{scene.id}_compare.png", [cmp_in], [rgb])
            new_asset = {"path": str(out_file)}
            if asset.bounds is not None:
                new_asset["bounds"] = list(asset.bounds)
            if asset.crs is not None:
                new_asset["crs"] = asset.crs
            row["images"][target_key] = new_asset
            processed += 1
        exported_scenes.append(row)

    out_catalog = args.output_catalog or (args.output / "catalog_colorized.json")
    out_catalog.parent.mkdir(parents=True, exist_ok=True)
    out_catalog.write_text(json.dumps({"scenes": exported_scenes}, indent=2) + "\n")
    print(f"Colorized {processed}/{len(scenes)} scenes (source={args.source!r} -> {target_key!r}); catalog saved to {out_catalog}")


if __name__ == "__main__":
    main()
