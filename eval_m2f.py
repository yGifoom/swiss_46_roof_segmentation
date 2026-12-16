"""Evaluate Mask2FormerRoofModel with single-scale vs overlapping weighted multi-scale inference."""
from __future__ import annotations

import os

_cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
if not _cvd:
    os.environ["CUDA_VISIBLE_DEVICES"] = "2"
elif "3" in [g.strip() for g in _cvd.split(",")]:
    raise RuntimeError(f"GPU 3 is off limits! Refusing to run with CUDA_VISIBLE_DEVICES={_cvd}")

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from roof_segmentation.mask2former_pipeline import (
    Mask2FormerRoofModel,
    MultiScaleRoof1946Dataset,
    RoofMetricsAccumulator,
    apply_1946_degradation,
    predict_multiscale,
)


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate Mask2FormerRoofModel (single vs overlapping multi-scale)")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--manifest", default="/rcp-scratch/students/giovanni_matteo_emma/swissimage_20000/manifest.jsonl")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--degrade-mode", default="1946rand", choices=["1946rand", "clean"])
    p.add_argument("--max-samples", type=int, default=500)
    p.add_argument("--scales", type=float, nargs="+", default=[1.0, 1.5])
    p.add_argument("--scale-weights", type=float, nargs="+", default=[0.55, 0.45])
    p.add_argument("--overlap", type=float, default=0.5)
    p.add_argument("--tta", action="store_true")
    p.add_argument("--output-json", default=None)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    train_args = ckpt.get("args", {})
    img_size = int(train_args.get("img_size", 512))
    pretrained = train_args.get("pretrained", "facebook/mask2former-swin-tiny-coco-instance")

    model = Mask2FormerRoofModel(pretrained_name=pretrained).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    ds = MultiScaleRoof1946Dataset(
        args.manifest,
        split=args.split,
        img_size=img_size,
        degrade_mode=args.degrade_mode,
        multiscale=False,
        max_samples=args.max_samples,
        seed=args.seed,
    )

    acc_single = RoofMetricsAccumulator(min_inst_area=max(16, int((img_size / 256) ** 2 * 16)))
    acc_ms = RoofMetricsAccumulator(min_inst_area=max(16, int((img_size / 256) ** 2 * 16)))

    for idx, rec in enumerate(ds.records):
        rng = np.random.default_rng(args.seed * 100003 + idx)
        img_nat = np.array(Image.open(ds.data_root / rec["image_path"]).convert("RGB"))
        lbl_nat = np.array(Image.open(ds.data_root / rec["label_path"]))
        gt = cv2.resize((lbl_nat > 0).astype(np.uint8), (img_size, img_size), interpolation=cv2.INTER_NEAREST) > 0

        if args.degrade_mode == "1946rand":
            # Degrade once at native 768->img_size physical scale so both single & multi-scale see identical 1946 scan
            im_eval = apply_1946_degradation(img_nat, rng, target_size=768, effective_scale_ratio=1.0)
        else:
            im_eval = img_nat

        p_single = predict_multiscale(
            model, im_eval, scales=(1.0,), base_hw=(img_size, img_size),
            patch_size=img_size, overlap=args.overlap, tta=False, device=device,
        )
        p_ms = predict_multiscale(
            model, im_eval, scales=args.scales, scale_weights=args.scale_weights,
            base_hw=(img_size, img_size), patch_size=img_size, overlap=args.overlap,
            tta=args.tta, device=device,
        )

        acc_single.update(p_single["roof_prob"] >= 0.5, gt, p_single["perimeter_prob"] >= 0.5)
        acc_ms.update(p_ms["roof_prob"] >= 0.5, gt, p_ms["perimeter_prob"] >= 0.5)

        if (idx + 1) % 100 == 0:
            print(f"Evaluated {idx + 1}/{len(ds.records)}", flush=True)

    res = {
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "degrade_mode": args.degrade_mode,
        "samples": len(ds.records),
        "single_scale": acc_single.compute(),
        "multiscale_overlapping": acc_ms.compute(),
    }
    print(json.dumps(res, indent=2), flush=True)
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
