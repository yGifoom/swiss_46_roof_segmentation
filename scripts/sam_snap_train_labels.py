"""Guarded SAM ViT-B label snapping on SWISSIMAGE 20,000 train split (0.1 m/px modern RGB only).

Refines parallax-shifted BFE Sonnendach roof boundaries (>0.5 m) using SAM ViT-B prompted with
padded GT boxes + interior distance peaks, accepting a proposal ONLY if it passes strict IoU,
area, vegetation, and RGB edge-gradient improvement guards. Val and test splits are never touched.
"""
from __future__ import annotations

import os

_cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
if not _cvd:
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
elif "3" in [g.strip() for g in _cvd.split(",")]:
    raise RuntimeError(f"GPU 3 is off limits! Refusing to run with CUDA_VISIBLE_DEVICES={_cvd}")

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from segment_anything import SamPredictor, sam_model_registry

cv2.setNumThreads(0)


def contour_gradient_score(mask_u8: np.ndarray, gmag: np.ndarray, k3: np.ndarray) -> float:
    ring = (cv2.dilate(mask_u8, k3) > 0) ^ (cv2.erode(mask_u8, k3) > 0)
    if ring.sum() < 8:
        return 0.0
    return float(gmag[ring].mean())


def keep_overlapping_component(cand_u8: np.ndarray, gt_bool: np.ndarray) -> np.ndarray:
    n_cc, cc_map = cv2.connectedComponents(cand_u8, connectivity=8)
    if n_cc <= 2:
        return cand_u8
    best_c, best_ov = 0, 0
    for c in range(1, n_cc):
        ov = int(((cc_map == c) & gt_bool).sum())
        if ov > best_ov:
            best_ov = ov
            best_c = c
    return (cc_map == best_c).astype(np.uint8) if best_c > 0 else cand_u8


def encode_012(roof_u8: np.ndarray, k5: np.ndarray) -> np.ndarray:
    """Encode binary roof footprint into 0=bg, 1=4px-centered-contour, 2=interior."""
    out = np.zeros_like(roof_u8, dtype=np.uint8)
    if roof_u8.max() == 0:
        return out
    dil = cv2.dilate(roof_u8, k5) > 0
    ero = cv2.erode(roof_u8, k5) > 0
    out[ero] = 2
    out[dil & (~ero)] = 1
    return out


def parse_args():
    p = argparse.ArgumentParser(description="Guarded SAM ViT-B snapping for SWISSIMAGE 20,000 train split")
    p.add_argument("--manifest", default="/rcp-scratch/students/giovanni_matteo_emma/swissimage_20000/manifest.jsonl")
    p.add_argument("--sam-checkpoint", default="/rcp-scratch/students/giovanni_matteo_emma/.santanto/models/sam_vit_b_01ec64.pth")
    p.add_argument("--output-dir", required=True, help="Directory to save snapped train label PNGs")
    p.add_argument("--box-pad-px", type=int, default=12, help="Box prompt padding in 0.1m pixels (12px = 1.2m)")
    p.add_argument("--min-iou", type=float, default=0.60)
    p.add_argument("--max-area-delta", type=float, default=0.25)
    p.add_argument("--min-grad-gain", type=float, default=1.08)
    p.add_argument("--max-samples", type=int, default=None, help="Optional limit for quick preview")
    p.add_argument("--preview-count", type=int, default=12)
    return p.parse_args()


def main():
    args = parse_args()
    manifest_path = Path(args.manifest)
    data_root = manifest_path.parent
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_recs = []
    with open(manifest_path) as f:
        for line in f:
            rec = json.loads(line)
            if rec["split"] == "train":
                train_recs.append(rec)
    if args.max_samples is not None:
        train_recs = train_recs[: args.max_samples]

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"SAM snapping {len(train_recs)} train tiles on {device} (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})", flush=True)

    sam = sam_model_registry["vit_b"](checkpoint=args.sam_checkpoint).to(device)
    sam.eval()
    predictor = SamPredictor(sam)

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    stats = {
        "total_images": len(train_recs),
        "skipped_existing": 0,
        "changed_images": 0,
        "total_buildings": 0,
        "accepted_snaps": 0,
        "rejected_low_iou": 0,
        "rejected_area": 0,
        "rejected_veg": 0,
        "rejected_no_grad_gain": 0,
    }
    preview_tiles = []

    def load_pair(rec):
        bn = rec["basename"]
        out_p = out_dir / f"{bn}.png"
        if out_p.exists():
            return bn, None, None, out_p
        im = np.array(Image.open(data_root / rec["image_path"]).convert("RGB"))
        lb = np.array(Image.open(data_root / rec["label_path"]))
        return bn, im, lb, out_p

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for idx, (bn, im, lb, out_p) in enumerate(pool.map(load_pair, train_recs), start=1):
            if im is None:
                stats["skipped_existing"] += 1
                continue

            H, W = lb.shape
            fg = (lb > 0).astype(np.uint8)
            n_cc, cc_map, cc_stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)

            # RGB gradient & vegetation proxy
            gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32)
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            gmag = np.sqrt(gx * gx + gy * gy)
            R, G, B = im[:, :, 0].astype(np.int16), im[:, :, 1].astype(np.int16), im[:, :, 2].astype(np.int16)
            is_veg = ((2 * G - R - B) > 25) & (G > 45)

            boxes = []
            pts = []
            comp_meta = []
            for c in range(1, n_cc):
                area = int(cc_stats[c, cv2.CC_STAT_AREA])
                if area < 120:
                    continue
                comp_mask = (cc_map == c)
                veg_gt = float(is_veg[comp_mask].mean())
                if veg_gt > 0.45:
                    continue
                x = int(cc_stats[c, cv2.CC_STAT_LEFT])
                y = int(cc_stats[c, cv2.CC_STAT_TOP])
                w = int(cc_stats[c, cv2.CC_STAT_WIDTH])
                h = int(cc_stats[c, cv2.CC_STAT_HEIGHT])
                bx0 = max(0, x - args.box_pad_px)
                by0 = max(0, y - args.box_pad_px)
                bx1 = min(W - 1, x + w + args.box_pad_px)
                by1 = min(H - 1, y + h + args.box_pad_px)

                # Interior peak point via distance transform on crop
                sub = comp_mask[y : y + h, x : x + w].astype(np.uint8)
                dt = cv2.distanceTransform(sub, cv2.DIST_L2, 3)
                py_l, px_l = np.unravel_index(int(np.argmax(dt)), dt.shape)
                boxes.append([bx0, by0, bx1, by1])
                pts.append([[x + int(px_l), y + int(py_l)]])
                comp_meta.append((c, area, veg_gt))

            stats["total_buildings"] += len(comp_meta)
            new_fg = fg.copy()
            img_changed = False

            if comp_meta:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                    predictor.set_image(im)
                    boxes_t = torch.tensor(boxes, dtype=torch.float32, device=device)
                    pts_t = torch.tensor(pts, dtype=torch.float32, device=device)
                    lbls_t = torch.ones((len(pts), 1), dtype=torch.int64, device=device)
                    tr_boxes = predictor.transform.apply_boxes_torch(boxes_t, (H, W))
                    tr_pts = predictor.transform.apply_coords_torch(pts_t, (H, W))
                    masks_pred, iou_preds, _ = predictor.predict_torch(
                        point_coords=tr_pts,
                        point_labels=lbls_t,
                        boxes=tr_boxes,
                        multimask_output=True,
                    )
                masks_np = masks_pred.cpu().numpy()  # [N, 3, H, W] bool

                for i, (c, area_gt, veg_gt) in enumerate(comp_meta):
                    gt_bool = (cc_map == c)
                    gt_u8 = gt_bool.astype(np.uint8)
                    g_gt = contour_gradient_score(gt_u8, gmag, k3)

                    best_cand = None
                    best_score = -1.0
                    fail_reason = "rejected_no_grad_gain"

                    for m_idx in range(3):
                        cand_u8 = keep_overlapping_component(masks_np[i, m_idx].astype(np.uint8), gt_bool)
                        cand_bool = cand_u8 > 0
                        inter = float((cand_bool & gt_bool).sum())
                        union = float((cand_bool | gt_bool).sum())
                        iou = inter / max(1.0, union)
                        if iou < args.min_iou:
                            fail_reason = "rejected_low_iou"
                            continue
                        area_ratio = float(cand_bool.sum()) / max(1.0, float(area_gt))
                        if abs(area_ratio - 1.0) > args.max_area_delta:
                            fail_reason = "rejected_area"
                            continue
                        veg_c = float(is_veg[cand_bool].mean())
                        if veg_c > veg_gt + 0.08:
                            fail_reason = "rejected_veg"
                            continue
                        g_c = contour_gradient_score(cand_u8, gmag, k3)
                        if g_c < g_gt * args.min_grad_gain:
                            fail_reason = "rejected_no_grad_gain"
                            continue
                        # Score by edge gain * IoU stability
                        sc = (g_c / max(1e-3, g_gt)) * iou
                        if sc > best_score:
                            best_score = sc
                            best_cand = cand_bool

                    if best_cand is not None:
                        new_fg[gt_bool] = 0
                        new_fg[best_cand] = 1
                        stats["accepted_snaps"] += 1
                        img_changed = True
                    else:
                        stats[fail_reason] += 1

            if img_changed:
                stats["changed_images"] += 1
                out_lbl = encode_012(new_fg, k5)
                Image.fromarray(out_lbl).save(out_p)
                if len(preview_tiles) < args.preview_count:
                    ov = im.copy()
                    # Original contour in yellow, SAM-snapped contour in bright cyan
                    orig_ring = (cv2.dilate(fg, k3) > 0) ^ (cv2.erode(fg, k3) > 0)
                    new_ring = (cv2.dilate(new_fg, k3) > 0) ^ (cv2.erode(new_fg, k3) > 0)
                    ov[orig_ring] = [255, 220, 0]
                    ov[new_ring] = [0, 255, 255]
                    preview_tiles.append(cv2.resize(ov, (384, 384), interpolation=cv2.INTER_AREA))
            else:
                # Save unchanged label so label_dir_override is complete & resumable
                Image.fromarray(lb).save(out_p)

            if idx % 500 == 0 or idx == len(train_recs):
                elapsed = time.time() - t0
                rate = idx / max(1e-3, elapsed)
                eta_min = (len(train_recs) - idx) / max(1e-3, rate) / 60.0
                print(
                    f"[{idx}/{len(train_recs)}] {rate:.1f} img/s | ETA {eta_min:.1f}m | "
                    f"changed_imgs={stats['changed_images']} accepted_snaps={stats['accepted_snaps']}/{stats['total_buildings']}",
                    flush=True,
                )

    (out_dir / "sam_snap_stats.json").write_text(json.dumps(stats, indent=2))
    if preview_tiles:
        cols = 4
        while len(preview_tiles) % cols != 0:
            preview_tiles.append(np.zeros_like(preview_tiles[0]))
        rows = [np.concatenate(preview_tiles[i : i + cols], axis=1) for i in range(0, len(preview_tiles), cols)]
        Image.fromarray(np.concatenate(rows, axis=0)).save(out_dir / "sam_snap_preview.png")
    print("SAM snapping complete:", json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
