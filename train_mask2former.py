"""Mask2Former (instance segmentation) for roofs. Run from the repository root.

Quick test:
  CUDA_VISIBLE_DEVICES=1 python train_mask2former.py --smoke --degrade --output /.../m2f-smoke
Full run:
  CUDA_VISIBLE_DEVICES=1 python train_mask2former.py --time-budget-min 360 --degrade --output /.../m2f-run1
"""
import os
import sys

# --- GPU 3 is off limits. The GPU must be chosen explicitly via CUDA_VISIBLE_DEVICES. ---
_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
if not _visible:
    sys.exit("Set CUDA_VISIBLE_DEVICES (e.g. CUDA_VISIBLE_DEVICES=1). GPU 3 is off limits.")
if "3" in [v.strip() for v in _visible.split(",")]:
    sys.exit("GPU 3 is off limits. Choose 0, 1 or 2.")

# transformers and scipy are installed in a personal folder; append (do not prepend) so that
# the shared environment's packages (numpy, torch) always take precedence.
sys.path.append(os.path.expanduser("~/m2f_pkgs"))

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from torch.nn import functional as F

from roof_segmentation.data import make_loader
from roof_segmentation.datasets import build_dataset, load_dataset_config

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def instances_from_mask(mask, min_area=4):
    """mask: (H, W) bool/0-1 -> (N, H, W) float, one mask per connected component."""
    labeled, count = ndimage.label(mask > 0.5)
    if count == 0:
        return np.zeros((0, *mask.shape), dtype=np.float32)
    masks = [(labeled == i) for i in range(1, count + 1)]
    masks = [m for m in masks if m.sum() >= min_area]
    if not masks:
        return np.zeros((0, *mask.shape), dtype=np.float32)
    return np.stack(masks).astype(np.float32)


def prepare_batch(batch, device):
    """Normalized images + instance targets. Samples without any roof are dropped."""
    images = batch["image"].float()
    valid = batch["valid"].bool()
    masks = batch["mask"]
    # Where labels are unreliable the image is blacked out and the label is background:
    # consistent for the model, and it does not occur at inference time.
    images = images * valid.float()
    keep, mask_labels, class_labels = [], [], []
    for i in range(images.shape[0]):
        inst = instances_from_mask(masks[i, 0].numpy())
        if len(inst) == 0:
            continue
        keep.append(i)
        mask_labels.append(torch.from_numpy(inst).to(device))
        class_labels.append(torch.zeros(len(inst), dtype=torch.long, device=device))
    if not keep:
        return None
    pixel_values = ((images[keep] - MEAN) / STD).to(device)
    return pixel_values, mask_labels, class_labels


@torch.no_grad()
def semantic_prediction(model, pixel_values, size):
    """Standard Mask2Former semantic inference: class-weighted sum of query masks."""
    out = model(pixel_values=pixel_values)
    cls = out.class_queries_logits.softmax(-1)[..., :-1]  # (B, Q, 1), drops the "no object" class
    mk = out.masks_queries_logits.sigmoid()  # (B, Q, h, w)
    seg = torch.einsum("bqc,bqhw->bchw", cls, mk)
    return F.interpolate(seg, size=size, mode="bilinear", align_corners=False)


@torch.no_grad()
def evaluate(model, loader, device, max_batches):
    model.eval()
    inter = union = 0.0
    pred_sum = true_sum = 0.0
    for step, batch in enumerate(loader):
        if max_batches and step >= max_batches:
            break
        images = batch["image"].float()
        valid = batch["valid"].bool()
        target = (batch["mask"] > 0.5) & valid
        pixel_values = (((images * valid.float()) - MEAN) / STD).to(device)
        seg = semantic_prediction(model, pixel_values, images.shape[-2:]).cpu()
        pred = (seg > 0.5) & valid
        inter += (pred & target).sum().item()
        union += (pred | target).sum().item()
        pred_sum += pred.sum().item()
        true_sum += target.sum().item()
    iou = inter / union if union else 0.0
    dice = 2 * inter / (pred_sum + true_sum) if (pred_sum + true_sum) else 0.0
    model.train()
    return iou, dice


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-config", type=Path, default=Path("configs/datasets/provided_roofs.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-name", default="facebook/mask2former-swin-tiny-coco-instance")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--time-budget-min", type=float, default=360, help="total training time in minutes")
    parser.add_argument("--max-val-batches", type=int, default=100)
    parser.add_argument("--interior-value", type=int, default=2, help="raw label value of the roof interior")
    parser.add_argument("--degrade", action="store_true",
                        help="grayscale + light blur + noise, to mimic the 1946 photos")
    parser.add_argument("--keep-color", action="store_true",
                        help="with --degrade: keep colour (no grayscale), e.g. for colourised photos")
    parser.add_argument("--degrade-factor", type=int, default=2,
                        help="downscale factor used by --degrade (4 is closer to the 1946 photos)")
    parser.add_argument("--smoke", action="store_true", help="quick test: a few iterations only")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from transformers import Mask2FormerForUniversalSegmentation

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")

    # Dataset: only the roof interior is "roof"; the contour becomes background so that
    # neighbouring roofs stay separated and each connected component is one instance.
    spec = load_dataset_config(args.dataset_config)
    spec.label_maps = {"automatic": {0: 0, 1: 0, 2: 0, args.interior_value: 1}}
    if args.degrade:
        spec.input_transforms = list(spec.input_transforms) + [
            *([] if args.keep_color else [{"name": "grayscale", "channels": 3}]),
            {"name": "downscale", "factor": args.degrade_factor, "restore_size": True},
            {"name": "gaussian_noise", "std": 0.03},
        ]
    train_data = build_dataset(spec, "train")
    val_data = build_dataset(spec, "val")
    train_loader = make_loader(train_data, args.batch_size, args.workers, shuffle=True,
                               seed=args.seed, pin_memory=True)
    val_loader = make_loader(val_data, args.batch_size, args.workers, seed=args.seed, pin_memory=True)
    print(f"train {len(train_data)} samples, val {len(val_data)} samples, degrade={args.degrade}", flush=True)

    model = Mask2FormerForUniversalSegmentation.from_pretrained(
        args.model_name, id2label={0: "roof"}, label2id={"roof": 0}, ignore_mismatched_sizes=True,
    ).to(device)
    model.train()

    backbone = [p for n, p in model.named_parameters() if "pixel_level_module.encoder" in n]
    others = [p for n, p in model.named_parameters() if "pixel_level_module.encoder" not in n]
    optimizer = torch.optim.AdamW(
        [{"params": backbone, "lr": args.lr * 0.1}, {"params": others, "lr": args.lr}], weight_decay=0.05)
    base_lrs = [g["lr"] for g in optimizer.param_groups]

    out = args.output.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))

    budget = args.time_budget_min * 60
    max_epochs = 1 if args.smoke else args.max_epochs
    max_train_batches = 20 if args.smoke else 0
    max_val_batches = 5 if args.smoke else args.max_val_batches
    start = time.time()
    best_iou, last_epoch_time = -1.0, 0.0
    for epoch in range(1, max_epochs + 1):
        epoch_start = time.time()
        train_data.set_epoch(epoch - 1)
        running, steps, skipped, n_inst = 0.0, 0, 0, 0
        for step, batch in enumerate(train_loader):
            if max_train_batches and step >= max_train_batches:
                break
            elapsed = time.time() - start
            if not args.smoke and elapsed > budget:
                break
            # Learning rate decays linearly with elapsed time (floor at 5%).
            scale = max(0.05, 1.0 - elapsed / budget) if not args.smoke else 1.0
            for g, lr0 in zip(optimizer.param_groups, base_lrs):
                g["lr"] = lr0 * scale
            prepared = prepare_batch(batch, device)
            if prepared is None:
                skipped += 1
                continue
            pixel_values, mask_labels, class_labels = prepared
            n_inst += sum(len(m) for m in mask_labels)
            outputs = model(pixel_values=pixel_values, mask_labels=mask_labels, class_labels=class_labels)
            loss = outputs.loss
            if not torch.isfinite(loss):
                print(f"non-finite loss at step {step}, skipping", flush=True)
                optimizer.zero_grad(set_to_none=True)
                continue
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += loss.item()
            steps += 1
            if step % 100 == 0:
                print(f"  epoch {epoch} step {step} loss={loss.item():.3f} "
                      f"instances/image={n_inst / max(1, (step + 1) * args.batch_size):.1f} "
                      f"t={elapsed / 60:.1f} min", flush=True)
        iou, dice = evaluate(model, val_loader, device, max_val_batches)
        last_epoch_time = time.time() - epoch_start
        elapsed = time.time() - start
        print(f"Epoch {epoch} train loss={running / max(1, steps):.4f} val IoU={iou:.4f} Dice={dice:.4f} "
              f"(epoch {last_epoch_time / 60:.1f} min, total {elapsed / 60:.1f} min, skipped {skipped})",
              flush=True)
        with open(out / "metrics.jsonl", "a") as handle:
            handle.write(json.dumps({"epoch": epoch, "train_loss": running / max(1, steps), "val_iou": iou,
                                     "val_dice": dice, "minutes": elapsed / 60}) + "\n")
        model.save_pretrained(out / "last")
        if iou > best_iou:
            best_iou = iou
            model.save_pretrained(out / "best")
        if args.smoke or elapsed + last_epoch_time * 1.1 > budget:
            break
    print(f"Done. Best val IoU={best_iou:.4f}. Models in {out}/best and {out}/last", flush=True)


if __name__ == "__main__":
    main()
