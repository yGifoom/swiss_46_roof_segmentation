"""Save a PNG comparing, for a few images: input | true roofs (green outlines) | predicted roofs (red outlines).

Usage (from the repository root):
  CUDA_VISIBLE_DEVICES=1 python show_predictions.py --model-dir /.../m2f-run1/best --degrade --n 6 \
      --output /.../m2f-run1/predictions_test.png
"""
import argparse
from pathlib import Path

# Importing train_mask2former applies the GPU guard (GPU 3 is off limits) and sets up ~/m2f_pkgs.
from train_mask2former import MEAN, STD, instances_from_mask

import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from torch.nn import functional as F

from evaluate_mask2former import predict_instances
from roof_segmentation.datasets import build_dataset, load_dataset_config

SCALE = 2  # enlarge each tile so the outlines are readable


def outlines(instances, color, base):
    """Draw the border of each instance (N, H, W) bool on the image `base` (H, W, 3) uint8."""
    out = base.copy()
    for m in instances:
        m = np.repeat(np.repeat(m, SCALE, 0), SCALE, 1)
        border = m & ~ndimage.binary_erosion(m)
        out[border] = color
    return out


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--dataset-config", type=Path, default=Path("configs/datasets/provided_roofs.json"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--n", type=int, default=6, help="number of images")
    parser.add_argument("--score-thr", type=float, default=0.5)
    parser.add_argument("--interior-value", type=int, default=2)
    parser.add_argument("--degrade", action="store_true")
    parser.add_argument("--keep-color", action="store_true",
                        help="with --degrade: keep colour (no grayscale), e.g. for colourised photos")
    parser.add_argument("--degrade-factor", type=int, default=2,
                        help="downscale factor used by --degrade (4 is closer to the 1946 photos)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from transformers import Mask2FormerForUniversalSegmentation

    device = torch.device("cuda")
    spec = load_dataset_config(args.dataset_config)
    spec.label_maps = {"automatic": {0: 0, 1: 0, 2: 0, args.interior_value: 1}}
    if args.degrade:
        spec.input_transforms = list(spec.input_transforms) + [
            *([] if args.keep_color else [{"name": "grayscale", "channels": 3}]),
            {"name": "downscale", "factor": args.degrade_factor, "restore_size": True},
            {"name": "gaussian_noise", "std": 0.03},
        ]
    data = build_dataset(spec, args.split)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(args.model_dir).to(device).eval()

    rows = []
    for i in np.linspace(0, len(data) - 1, args.n).astype(int):
        sample = data[int(i)]
        image = sample["image"].float().unsqueeze(0)
        valid = sample["valid"].bool().unsqueeze(0)
        target = ((sample["mask"] > 0.5) & sample["valid"].bool())[0].numpy()
        pixel_values = (((image * valid.float()) - MEAN) / STD).to(device)
        out = model(pixel_values=pixel_values)
        cls = out.class_queries_logits.softmax(-1)[0, :, 0]
        masks = out.masks_queries_logits.sigmoid()
        masks = F.interpolate(masks, size=image.shape[-2:], mode="bilinear", align_corners=False)[0]
        pred = predict_instances(cls, masks, args.score_thr).cpu().numpy()
        gt = instances_from_mask(target).astype(bool)
        print(f"image {int(i)}: true roofs {len(gt)}, predicted roofs {len(pred)}")

        rgb = (image[0].clamp(0, 1) * 255).byte().permute(1, 2, 0).numpy()
        rgb = np.repeat(np.repeat(rgb, SCALE, 0), SCALE, 1)
        rows.append(np.hstack([rgb, outlines(gt, (0, 255, 0), rgb), outlines(pred, (255, 0, 0), rgb)]))

    canvas = np.vstack(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(args.output)
    print(f"Saved {args.output}. Columns: input | true roofs (green) | predicted roofs (red).")


if __name__ == "__main__":
    main()