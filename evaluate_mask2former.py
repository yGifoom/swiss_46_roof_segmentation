"""Evaluate a trained Mask2Former on a dataset split: pixel IoU/Dice and per-roof (instance) metrics.

Usage (from the repository root):
  CUDA_VISIBLE_DEVICES=1 python evaluate_mask2former.py --model-dir /.../m2f-run1/best --degrade \
      --output /.../m2f-run1/eval_test.json
Quick check that the script works:
  CUDA_VISIBLE_DEVICES=1 python evaluate_mask2former.py --model-dir /.../m2f-run1/best --max-batches 5
"""
import argparse
import json
from pathlib import Path

# Importing train_mask2former applies the GPU guard (GPU 3 is off limits) and sets up ~/m2f_pkgs.
from train_mask2former import MEAN, STD, instances_from_mask

import torch
from torch.nn import functional as F

from roof_segmentation.data import make_loader
from roof_segmentation.datasets import build_dataset, load_dataset_config


def predict_instances(class_probs, mask_probs, score_thr, min_area=4):
    """class_probs (Q,), mask_probs (Q, H, W) in [0, 1] -> (N, H, W) bool tensor of disjoint roof instances."""
    empty = mask_probs.new_zeros((0, *mask_probs.shape[-2:]), dtype=torch.bool)
    keep = class_probs > score_thr
    if not keep.any():
        return empty
    masks = mask_probs[keep]
    scores = class_probs[keep][:, None, None] * masks
    owner = scores.argmax(0)  # each pixel goes to the most confident query
    binary = masks > 0.5
    instances = [binary[k] & (owner == k) for k in range(masks.shape[0])]
    instances = [m for m in instances if m.sum() >= min_area]
    return torch.stack(instances) if instances else empty


def count_matches(pred, gt, threshold=0.5):
    """pred (P, H, W) and gt (G, H, W) bool -> number of ground-truth roofs matched with IoU > threshold."""
    if len(pred) == 0 or len(gt) == 0:
        return 0
    p, g = pred.flatten(1).float(), gt.flatten(1).float()
    inter = p @ g.T
    union = p.sum(1)[:, None] + g.sum(1)[None] - inter
    iou = inter / union.clamp(min=1)
    return int((iou.max(0).values > threshold).sum())


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True, help="e.g. .../m2f-run1/best")
    parser.add_argument("--dataset-config", type=Path, default=Path("configs/datasets/provided_roofs.json"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--score-thr", type=float, default=0.5, help="minimum roof probability of a query")
    parser.add_argument("--interior-value", type=int, default=2)
    parser.add_argument("--degrade", action="store_true", help="same grayscale/blur as in training")
    parser.add_argument("--keep-color", action="store_true",
                        help="with --degrade: keep colour (no grayscale), e.g. for colourised photos")
    parser.add_argument("--degrade-factor", type=int, default=2,
                        help="downscale factor used by --degrade (4 is closer to the 1946 photos)")
    parser.add_argument("--max-batches", type=int, default=0, help="0 = whole split")
    parser.add_argument("--output", type=Path, help="write the metrics as JSON")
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
    loader = make_loader(data, args.batch_size, args.workers, seed=42, pin_memory=True)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(args.model_dir).to(device).eval()
    print(f"{args.split}: {len(data)} images, model {args.model_dir}", flush=True)

    inter = union = pred_sum = true_sum = 0.0
    images_seen = n_gt = n_pred = n_tp = 0
    for step, batch in enumerate(loader):
        if args.max_batches and step >= args.max_batches:
            break
        images = batch["image"].float()
        valid = batch["valid"].bool()
        target = (batch["mask"] > 0.5) & valid
        pixel_values = (((images * valid.float()) - MEAN) / STD).to(device)
        out = model(pixel_values=pixel_values)
        cls = out.class_queries_logits.softmax(-1)[..., 0]  # (B, Q) probability of "roof"
        masks = out.masks_queries_logits.sigmoid()
        masks = F.interpolate(masks, size=images.shape[-2:], mode="bilinear", align_corners=False)

        # Pixel metrics: probability-weighted sum of the query masks.
        semantic = torch.einsum("bq,bqhw->bhw", cls, masks).cpu()[:, None] > 0.5
        semantic &= valid
        inter += (semantic & target).sum().item()
        union += (semantic | target).sum().item()
        pred_sum += semantic.sum().item()
        true_sum += target.sum().item()

        # Roof metrics: one predicted instance per confident query, matched to the true roofs.
        for b in range(images.shape[0]):
            pred = predict_instances(cls[b], masks[b], args.score_thr)
            pred = pred & valid[b, 0].to(device)[None]
            if len(pred):
                pred = pred[pred.flatten(1).sum(1) >= 4]
            gt = torch.from_numpy(instances_from_mask(target[b, 0].numpy())).bool().to(device)
            n_gt += len(gt)
            n_pred += len(pred)
            n_tp += count_matches(pred, gt)
        images_seen += images.shape[0]
        if step % 50 == 0:
            print(f"  batch {step} done", flush=True)

    precision = n_tp / n_pred if n_pred else 0.0
    recall = n_tp / n_gt if n_gt else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    results = {
        "split": args.split, "images": images_seen, "model": str(args.model_dir), "degrade": args.degrade,
        "pixel_iou": inter / union if union else 0.0,
        "pixel_dice": 2 * inter / (pred_sum + true_sum) if pred_sum + true_sum else 0.0,
        "true_roofs": n_gt, "predicted_roofs": n_pred, "matched_roofs": n_tp,
        "roof_precision": precision, "roof_recall": recall, "roof_f1": f1,
        "predicted_over_true": n_pred / n_gt if n_gt else 0.0,
    }
    print(json.dumps(results, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2))
        print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
