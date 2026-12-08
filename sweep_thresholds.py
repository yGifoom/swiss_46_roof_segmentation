"""Evaluate several (score threshold, minimum roof area) combinations in a single pass over a split.

Usage (from the repository root):
  CUDA_VISIBLE_DEVICES=1 python sweep_thresholds.py --model-dir /.../m2f-run1/best --degrade \
      --output /.../m2f-run1/sweep_test.json
"""
import argparse
import json
from pathlib import Path

# Importing train_mask2former applies the GPU guard (GPU 3 is off limits) and sets up ~/m2f_pkgs.
from train_mask2former import MEAN, STD, instances_from_mask

import torch
from torch.nn import functional as F

from evaluate_mask2former import count_matches, predict_instances
from roof_segmentation.data import make_loader
from roof_segmentation.datasets import build_dataset, load_dataset_config


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--dataset-config", type=Path, default=Path("configs/datasets/provided_roofs.json"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.6, 0.7, 0.8, 0.9, 0.95])
    parser.add_argument("--min-areas", type=int, nargs="+", default=[4, 20, 50],
                        help="discard predicted roofs smaller than this many pixels")
    parser.add_argument("--interior-value", type=int, default=2)
    parser.add_argument("--degrade", action="store_true")
    parser.add_argument("--max-batches", type=int, default=0, help="0 = whole split")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    from transformers import Mask2FormerForUniversalSegmentation

    device = torch.device("cuda")
    spec = load_dataset_config(args.dataset_config)
    spec.label_maps = {"automatic": {0: 0, 1: 0, 2: 0, args.interior_value: 1}}
    if args.degrade:
        spec.input_transforms = list(spec.input_transforms) + [
            {"name": "grayscale", "channels": 3},
            {"name": "downscale", "factor": 2, "restore_size": True},
            {"name": "gaussian_noise", "std": 0.03},
        ]
    data = build_dataset(spec, args.split)
    loader = make_loader(data, args.batch_size, args.workers, seed=42, pin_memory=True)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(args.model_dir).to(device).eval()

    combos = [(t, a) for t in args.thresholds for a in args.min_areas]
    n_pred = {c: 0 for c in combos}
    n_tp = {c: 0 for c in combos}
    n_gt = 0
    for step, batch in enumerate(loader):
        if args.max_batches and step >= args.max_batches:
            break
        images = batch["image"].float()
        valid = batch["valid"].bool()
        target = (batch["mask"] > 0.5) & valid
        pixel_values = (((images * valid.float()) - MEAN) / STD).to(device)
        out = model(pixel_values=pixel_values)
        cls = out.class_queries_logits.softmax(-1)[..., 0]
        masks = out.masks_queries_logits.sigmoid()
        masks = F.interpolate(masks, size=images.shape[-2:], mode="bilinear", align_corners=False)
        for b in range(images.shape[0]):
            gt = torch.from_numpy(instances_from_mask(target[b, 0].numpy())).bool().to(device)
            n_gt += len(gt)
            for thr, area in combos:
                pred = predict_instances(cls[b], masks[b], thr)
                pred = pred & valid[b, 0].to(device)[None]
                if len(pred):
                    pred = pred[pred.flatten(1).sum(1) >= area]
                n_pred[(thr, area)] += len(pred)
                n_tp[(thr, area)] += count_matches(pred, gt)
        if step % 50 == 0:
            print(f"  batch {step} done", flush=True)

    rows = []
    print(f"true roofs: {n_gt}")
    print(f"{'thr':>5} {'min_area':>8} {'pred':>7} {'precision':>9} {'recall':>7} {'F1':>6}")
    for thr, area in combos:
        p = n_tp[(thr, area)] / n_pred[(thr, area)] if n_pred[(thr, area)] else 0.0
        r = n_tp[(thr, area)] / n_gt if n_gt else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        rows.append({"score_thr": thr, "min_area": area, "predicted": n_pred[(thr, area)],
                     "matched": n_tp[(thr, area)], "precision": p, "recall": r, "f1": f1})
        print(f"{thr:>5} {area:>8} {n_pred[(thr, area)]:>7} {p:>9.3f} {r:>7.3f} {f1:>6.3f}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"true_roofs": n_gt, "results": rows}, indent=2))
        print(f"Saved {args.output}")


if __name__ == "__main__":
    main()