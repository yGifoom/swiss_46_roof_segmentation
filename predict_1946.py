"""Run the roof model on real 1946 imagery and on today's imagery of the same places (downloaded from swisstopo).

Each row of the PNG is one place at one scale:
  1946 photo | 1946 + predicted roofs (red) | today's photo (made grayscale) | today + predicted roofs (red)

Usage (from the repository root):
  CUDA_VISIBLE_DEVICES=1 python predict_1946.py --model-dir /.../m2f-run1/best \
      --output /.../m2f-run1/predictions_1946.png
"""
import argparse
from pathlib import Path

# Importing train_mask2former applies the GPU guard (GPU 3 is off limits) and sets up ~/m2f_pkgs.
from train_mask2former import MEAN, STD

import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from torch.nn import functional as F

from evaluate_mask2former import predict_instances
from roof_segmentation.viewer.service import PRESETS, WMSProvider

SIZE = 256   # pixels of each downloaded patch (same as the training images)
SCALE = 2    # enlarge each tile so the outlines are readable


def fetch_patch(provider, source, east, north, extent):
    """Download a square patch of `extent` metres centred on (east, north), LV95. Tries both axis orders."""
    half = extent / 2
    candidates = [(east - half, north - half, east + half, north + half),
                  (north - half, east - half, north + half, east + half)]
    last = None
    for bounds in candidates:
        try:
            patch = provider.fetch(source, bounds, (SIZE, SIZE))
        except ValueError as error:
            last = error
            continue
        if patch.valid.float().mean() > 0.5:
            return patch
        last = "mostly empty image"
    raise RuntimeError(f"No usable image for layer {source} at {east:.0f},{north:.0f}: {last}")


def degrade(values):
    """Same idea as --degrade in training: grayscale, half resolution, light noise."""
    gray = values.mean(0, keepdim=True).expand(3, -1, -1)
    small = F.avg_pool2d(gray[None], 2)
    gray = F.interpolate(small, size=gray.shape[-2:], mode="bilinear", align_corners=False)[0]
    return (gray + 0.03 * torch.randn_like(gray)).clamp(0, 1)


def to_rgb(values):
    rgb = (values.clamp(0, 1) * 255).byte().permute(1, 2, 0).numpy()
    return np.repeat(np.repeat(rgb, SCALE, 0), SCALE, 1)


def outlines(instances, color, base):
    out = base.copy()
    for m in instances:
        m = np.repeat(np.repeat(m, SCALE, 0), SCALE, 1)
        out[m & ~ndimage.binary_erosion(m)] = color
    return out


@torch.no_grad()
def predict(model, device, values, valid, score_thr, min_area):
    pixel_values = (((values * valid.float())[None] - MEAN) / STD).to(device)
    out = model(pixel_values=pixel_values)
    cls = out.class_queries_logits.softmax(-1)[0, :, 0]
    masks = out.masks_queries_logits.sigmoid()
    masks = F.interpolate(masks, size=values.shape[-2:], mode="bilinear", align_corners=False)[0]
    pred = predict_instances(cls, masks, score_thr).cpu().numpy()
    if len(pred):
        pred = pred & valid.numpy()
        pred = pred[pred.reshape(len(pred), -1).sum(1) >= min_area]
    return pred


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--places", nargs="+", default=["cathedral", "ecublens", "saint_sulpice"])
    parser.add_argument("--extents", type=float, nargs="+", default=[64, 128],
                        help="side of each patch in metres (smaller = roofs look bigger)")
    parser.add_argument("--score-thr", type=float, default=0.8)
    parser.add_argument("--min-area", type=int, default=50)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from transformers import Mask2FormerForUniversalSegmentation

    device = torch.device("cuda")
    model = Mask2FormerForUniversalSegmentation.from_pretrained(args.model_dir).to(device).eval()
    provider = WMSProvider()
    presets = {p["id"]: p for p in PRESETS if "center" in p}

    rows = []
    for place in args.places:
        east, north = presets[place]["center"]
        for extent in args.extents:
            p46 = fetch_patch(provider, "1946", east, north, extent)
            p26 = fetch_patch(provider, "2026", east, north, extent)
            v26 = degrade(p26.image)
            pred46 = predict(model, device, p46.image, p46.valid, args.score_thr, args.min_area)
            pred26 = predict(model, device, v26, p26.valid, args.score_thr, args.min_area)
            print(f"row {len(rows) + 1}: {place}, {extent:.0f} m -> 1946: {len(pred46)} roofs, today: {len(pred26)} roofs")
            im46, im26 = to_rgb(p46.image), to_rgb(v26)
            rows.append(np.hstack([im46, outlines(pred46, (255, 0, 0), im46),
                                   im26, outlines(pred26, (255, 0, 0), im26)]))

    canvas = np.vstack(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(args.output)
    print(f"Saved {args.output}. Columns: 1946 | 1946 + roofs | today | today + roofs.")


if __name__ == "__main__":
    main()