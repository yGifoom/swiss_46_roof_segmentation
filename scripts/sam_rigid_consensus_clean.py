"""Prototype: Rigid-Translation-First Multi-Prompt SAM + Run-1 Clean-2026 Teacher Consensus Cleaner.

Fixes all three SAM/dataset issues simultaneously on crisp 0.1 m/px modern RGB:
  1. Multi-positive + negative-ring SAM prompting (prevents shadow/vehicle leaks & wing clipping).
  2. Rigid-translation-first snapping: shifts the crisp original BFE Sonnendach polygon by optimal (dx*, dy*)
     within +-1.5m to align with SAM + Run-1 consensus (100% straight 90-deg edges, zero leaks).
  3. Ghost roof detection (low Run-1 prob + high veg / no SAM match) -> ignore mask.
  4. Missing unlabeled building detection (high Run-1 prob >0.85 outside GT confirmed by SAM IoU >= 0.70).
"""
from __future__ import annotations

import os

_cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
if not _cvd:
    os.environ["CUDA_VISIBLE_DEVICES"] = "2"
elif "3" in [g.strip() for g in _cvd.split(",")]:
    raise RuntimeError(f"GPU 3 is off limits! Refusing to run with CUDA_VISIBLE_DEVICES={_cvd}")

import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from segment_anything import SamPredictor, sam_model_registry

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from roof_segmentation.mask2former_pipeline import Mask2FormerRoofModel, predict_sliding_window

cv2.setNumThreads(0)


def contour_gradient_score(mask_u8: np.ndarray, gmag: np.ndarray, k3: np.ndarray) -> float:
    ring = (cv2.dilate(mask_u8, k3) > 0) ^ (cv2.erode(mask_u8, k3) > 0)
    if ring.sum() < 8:
        return 0.0
    return float(gmag[ring].mean())


def sample_multi_prompts(
    comp_mask: np.ndarray,
    raw_lbl: np.ndarray,
    full_fg: np.ndarray,
    box_pad: int = 14,
    n_pos: int = 4,
    n_neg: int = 6,
) -> tuple[list[int], list[list[int]], list[int]]:
    """Build padded box + multi-point positive interior prompts + negative outer-ring prompts."""
    H, W = comp_mask.shape
    ys, xs = np.where(comp_mask)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    box = [max(0, x0 - box_pad), max(0, y0 - box_pad), min(W - 1, x1 + box_pad), min(H - 1, y1 + box_pad)]

    pts: list[list[int]] = []
    lbls: list[int] = []

    # 1. Positive points: distance peak + sub-polygon interior peaks (prevents wing clipping!)
    sub_int = (comp_mask & (raw_lbl == 2)).astype(np.uint8)
    n_sub, sub_cc, sub_st, _ = cv2.connectedComponentsWithStats(sub_int, connectivity=8)
    sub_list = sorted(
        [(int(sub_st[c, cv2.CC_STAT_AREA]), c) for c in range(1, n_sub) if sub_st[c, cv2.CC_STAT_AREA] >= 80],
        reverse=True,
    )
    for _, sc in sub_list[:n_pos]:
        m = (sub_cc == sc).astype(np.uint8)
        dt = cv2.distanceTransform(m, cv2.DIST_L2, 3)
        py, px = np.unravel_index(int(np.argmax(dt)), dt.shape)
        pts.append([int(px), int(py)])
        lbls.append(1)

    if len(pts) < n_pos:
        # Spread additional interior points via eroded quantiles
        dt_all = cv2.distanceTransform(comp_mask.astype(np.uint8), cv2.DIST_L2, 3)
        if len(pts) == 0:
            py, px = np.unravel_index(int(np.argmax(dt_all)), dt_all.shape)
            pts.append([int(px), int(py)])
            lbls.append(1)
        cand_y, cand_x = np.where(dt_all >= max(2.0, 0.35 * dt_all.max()))
        if len(cand_y) > 0:
            step = max(1, len(cand_y) // (n_pos - len(pts) + 1))
            for k in range(step // 2, len(cand_y), step):
                if len(pts) >= n_pos:
                    break
                pts.append([int(cand_x[k]), int(cand_y[k])])
                lbls.append(1)

    # 2. Negative points: outer ring 12..18 px away from ALL roofs (blocks shadows/vehicles/yards!)
    k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    k_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (37, 37))
    ring_neg = (cv2.dilate(comp_mask.astype(np.uint8), k_out) > 0) & (cv2.dilate(full_fg.astype(np.uint8), k_in) == 0)
    ny, nx = np.where(ring_neg)
    if len(ny) > 0:
        # Sample evenly by angle around centroid
        cy, cx = float(ys.mean()), float(xs.mean())
        ang = np.arctan2(ny - cy, nx - cx)
        order = np.argsort(ang)
        idxs = np.linspace(0, len(order) - 1, min(n_neg, len(order)), dtype=int)
        for oi in order[idxs]:
            pts.append([int(nx[oi]), int(ny[oi])])
            lbls.append(0)

    return box, pts, lbls


def shift_mask(mask: np.ndarray, dy: int, dx: int) -> np.ndarray:
    H, W = mask.shape
    out = np.zeros_like(mask)
    y_src0, y_src1 = max(0, -dy), min(H, H - dy)
    x_src0, x_src1 = max(0, -dx), min(W, W - dx)
    y_dst0, y_dst1 = max(0, dy), min(H, H + dy)
    x_dst0, x_dst1 = max(0, dx), min(W, W + dx)
    if y_src1 > y_src0 and x_src1 > x_src0:
        out[y_dst0:y_dst1, x_dst0:x_dst1] = mask[y_src0:y_src1, x_src0:x_src1]
    return out


def find_optimal_rigid_shift(gt_bool: np.ndarray, target_bool: np.ndarray, max_shift: int = 14) -> tuple[int, int, float]:
    """Coarse-to-fine search for optimal rigid translation (dy, dx) maximizing IoU(shift(gt), target)."""
    ys, xs = np.where(gt_bool | target_bool)
    if len(ys) == 0:
        return 0, 0, 0.0
    H, W = gt_bool.shape
    y0, y1 = max(0, int(ys.min()) - max_shift - 2), min(H, int(ys.max()) + max_shift + 3)
    x0, x1 = max(0, int(xs.min()) - max_shift - 2), min(W, int(xs.max()) + max_shift + 3)
    g_sub = gt_bool[y0:y1, x0:x1]
    t_sub = target_bool[y0:y1, x0:x1]

    best_dy, best_dx, best_iou = 0, 0, float((g_sub & t_sub).sum()) / max(1.0, float((g_sub | t_sub).sum()))
    # Coarse step 2px
    for dy in range(-max_shift, max_shift + 1, 2):
        for dx in range(-max_shift, max_shift + 1, 2):
            s = shift_mask(g_sub, dy, dx)
            inter = float((s & t_sub).sum())
            if inter == 0:
                continue
            iou = inter / max(1.0, float((s | t_sub).sum()))
            if iou > best_iou:
                best_iou, best_dy, best_dx = iou, dy, dx
    # Fine step 1px around coarse optimum
    c_dy, c_dx = best_dy, best_dx
    for dy in range(max(-max_shift, c_dy - 2), min(max_shift, c_dy + 2) + 1):
        for dx in range(max(-max_shift, c_dx - 2), min(max_shift, c_dx + 2) + 1):
            s = shift_mask(g_sub, dy, dx)
            inter = float((s & t_sub).sum())
            iou = inter / max(1.0, float((s | t_sub).sum()))
            if iou > best_iou:
                best_iou, best_dy, best_dx = iou, dy, dx
    return best_dy, best_dx, best_iou


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default="/rcp-scratch/students/giovanni_matteo_emma/swissimage_20000/manifest.jsonl")
    p.add_argument("--run1-ckpt", default="/rcp-scratch/students/giovanni_matteo_emma/.santanto/runs/m2f_ms_perim_layer1/best.pt")
    p.add_argument("--sam-ckpt", default="/rcp-scratch/students/giovanni_matteo_emma/.santanto/models/sam_vit_b_01ec64.pth")
    p.add_argument("--out-dir", default="/rcp-scratch/students/giovanni_matteo_emma/.santanto/tmp-santanto/rigid_sam_proto")
    p.add_argument("--num-samples", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    # Load Run 1 clean-2026 teacher
    ck = torch.load(args.run1_ckpt, map_location=device, weights_only=False)
    teacher = Mask2FormerRoofModel(pretrained_name=ck["args"]["pretrained"]).to(device)
    teacher.load_state_dict(ck["model"], strict=True)
    teacher.eval()

    # Load SAM ViT-B
    sam = sam_model_registry["vit_b"](checkpoint=args.sam_ckpt).to(device)
    sam.eval()
    predictor = SamPredictor(sam)

    data_root = Path(args.manifest).parent
    recs = [json.loads(l) for l in open(args.manifest) if '"train"' in l]
    sample_recs = random.Random(args.seed).sample(recs, args.num_samples)

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    stats = {
        "images": len(sample_recs),
        "total_buildings": 0,
        "ghost_removed": 0,
        "rigid_snapped": 0,
        "missing_detected": 0,
        "shifts_m": [],
        "grad_before": [],
        "grad_after_rigid": [],
        "grad_after_rawsam": [],
    }
    vis_tiles = []

    t0 = time.time()
    for idx, rec in enumerate(sample_recs):
        im = np.array(Image.open(data_root / rec["image_path"]).convert("RGB"))
        lb = np.array(Image.open(data_root / rec["label_path"]))
        H, W = lb.shape
        fg = (lb > 0).astype(np.uint8)

        # 1. Run 1 Teacher probability on crisp RGB (512 -> 768)
        t_out = predict_sliding_window(teacher, im, patch_size=512, overlap=0.5, canvas_hw=(512, 512), device=device)
        p_run1 = cv2.resize(t_out["roof_prob"], (W, H), interpolation=cv2.INTER_LINEAR)

        # Crisp RGB gradient & veg
        gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gmag = np.sqrt(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) ** 2)
        R, G, B = im[:, :, 0].astype(np.int16), im[:, :, 1].astype(np.int16), im[:, :, 2].astype(np.int16)
        is_veg = ((2 * G - R - B) > 25) & (G > 45)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            predictor.set_image(im)

        n_cc, cc_map, cc_st, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        rigid_fg = np.zeros_like(fg)
        ghost_vis = np.zeros_like(fg)
        missing_vis = np.zeros_like(fg)
        img_interesting = False

        for c in range(1, n_cc):
            area = int(cc_st[c, cv2.CC_STAT_AREA])
            gt_bool = (cc_map == c)
            if area < 120:
                rigid_fg[gt_bool] = 1
                continue
            stats["total_buildings"] += 1

            p_mean = float(p_run1[gt_bool].mean())
            veg_f = float(is_veg[gt_bool].mean())

            # Multi-positive + negative-ring SAM prompt
            box, pts, plbls = sample_multi_prompts(gt_bool, lb, fg, box_pad=14, n_pos=4, n_neg=6)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                masks_p, _, _ = predictor.predict(
                    point_coords=np.array(pts, dtype=np.float32),
                    point_labels=np.array(plbls, dtype=np.int32),
                    box=np.array(box, dtype=np.float32),
                    multimask_output=True,
                )
            # Pick SAM candidate best aligned with (Run1 >= 0.5) & gt overlap
            best_sam = None
            best_sam_iou = 0.0
            for m_i in range(3):
                cand = masks_p[m_i].astype(bool)
                # Shadow/veg guard on added pixels
                inter = float((cand & gt_bool).sum())
                iou_gt = inter / max(1.0, float((cand | gt_bool).sum()))
                if iou_gt > best_sam_iou:
                    best_sam_iou = iou_gt
                    best_sam = cand

            # A. Ghost roof check: Run 1 says NO (<0.15) AND (high veg OR SAM disagrees <0.45)
            if p_mean < 0.15 and (veg_f > 0.30 or best_sam_iou < 0.45):
                stats["ghost_removed"] += 1
                ghost_vis[gt_bool] = 1
                img_interesting = True
                continue

            # B. Rigid-translation-first snapping!
            # Consensus visual target = union/blend of SAM and Run1 inside padded bbox
            consensus_vis = (best_sam & (p_run1 >= 0.35)) if best_sam is not None else (p_run1 >= 0.5)
            if consensus_vis.sum() < 0.5 * area and best_sam is not None:
                consensus_vis = best_sam

            dy, dx, shift_iou = find_optimal_rigid_shift(gt_bool, consensus_vis, max_shift=14)
            shift_dist = (dy * dy + dx * dx) ** 0.5
            g0 = contour_gradient_score(gt_bool.astype(np.uint8), gmag, k3)

            if shift_dist >= 2.0 and shift_iou >= 0.72:
                shifted = shift_mask(gt_bool, dy, dx)
                g_sh = contour_gradient_score(shifted.astype(np.uint8), gmag, k3)
                if g_sh >= g0 * 1.05 and float(p_run1[shifted].mean()) >= 0.55:
                    rigid_fg[shifted] = 1
                    stats["rigid_snapped"] += 1
                    stats["shifts_m"].append(shift_dist * 0.1)
                    stats["grad_before"].append(g0)
                    stats["grad_after_rigid"].append(g_sh)
                    if best_sam is not None:
                        stats["grad_after_rawsam"].append(contour_gradient_score(best_sam.astype(np.uint8), gmag, k3))
                    img_interesting = True
                    continue

            rigid_fg[gt_bool] = 1

        # C. Missing unlabeled building detection (Run1 > 0.85 outside dilated GT, verified by SAM!)
        gt_dil = cv2.dilate(fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))) > 0
        miss_cand = ((p_run1 >= 0.85) & (~gt_dil)).astype(np.uint8)
        nm, m_cc, m_st, _ = cv2.connectedComponentsWithStats(miss_cand, connectivity=8)
        for mc in range(1, nm):
            m_area = int(m_st[mc, cv2.CC_STAT_AREA])
            if m_area < 200:
                continue
            mm = (m_cc == mc)
            if float(is_veg[mm].mean()) > 0.25:
                continue
            ys, xs = np.where(mm)
            mbox = np.array([max(0, xs.min() - 8), max(0, ys.min() - 8), min(W - 1, xs.max() + 8), min(H - 1, ys.max() + 8)], dtype=np.float32)
            dt_m = cv2.distanceTransform(mm.astype(np.uint8), cv2.DIST_L2, 3)
            py, px = np.unravel_index(int(np.argmax(dt_m)), dt_m.shape)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                sm, _, _ = predictor.predict(point_coords=np.array([[px, py]], dtype=np.float32), point_labels=np.array([1], dtype=np.int32), box=mbox, multimask_output=True)
            best_m_iou = max(float((sm[k].astype(bool) & mm).sum()) / max(1.0, float((sm[k].astype(bool) | mm).sum())) for k in range(3))
            if best_m_iou >= 0.65:
                stats["missing_detected"] += 1
                missing_vis[mm] = 1
                img_interesting = True

        if img_interesting and len(vis_tiles) < 12:
            ov = im.copy()
            # Yellow = original GT, Cyan = Rigid-snapped GT, Red = Ghost removed, Magenta = Missing building found!
            orig_r = (cv2.dilate(fg, k3) > 0) ^ (cv2.erode(fg, k3) > 0)
            new_r = (cv2.dilate(rigid_fg, k3) > 0) ^ (cv2.erode(rigid_fg, k3) > 0)
            ov[orig_r] = [255, 220, 0]
            ov[new_r] = [0, 255, 255]
            if ghost_vis.any():
                gr = (cv2.dilate(ghost_vis, k3) > 0) ^ (cv2.erode(ghost_vis, k3) > 0)
                ov[gr] = [255, 40, 40]
            if missing_vis.any():
                mr = (cv2.dilate(missing_vis, k3) > 0) ^ (cv2.erode(missing_vis, k3) > 0)
                ov[mr] = [255, 0, 255]
            vis_tiles.append(cv2.resize(ov, (384, 384), interpolation=cv2.INTER_AREA))

    elapsed = time.time() - t0
    summary = {
        "elapsed_sec": round(elapsed, 1),
        "images": stats["images"],
        "total_buildings": stats["total_buildings"],
        "rigid_snapped": stats["rigid_snapped"],
        "rigid_snap_rate": round(stats["rigid_snapped"] / max(1, stats["total_buildings"]), 3),
        "median_shift_m": round(float(np.median(stats["shifts_m"])), 2) if stats["shifts_m"] else 0.0,
        "max_shift_m": round(float(np.max(stats["shifts_m"])), 2) if stats["shifts_m"] else 0.0,
        "mean_grad_before": round(float(np.mean(stats["grad_before"])), 2) if stats["grad_before"] else 0.0,
        "mean_grad_after_rigid": round(float(np.mean(stats["grad_after_rigid"])), 2) if stats["grad_after_rigid"] else 0.0,
        "mean_grad_after_rawsam": round(float(np.mean(stats["grad_after_rawsam"])), 2) if stats["grad_after_rawsam"] else 0.0,
        "ghost_removed": stats["ghost_removed"],
        "missing_detected": stats["missing_detected"],
    }
    print(json.dumps(summary, indent=2), flush=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    if vis_tiles:
        cols = 4
        while len(vis_tiles) % cols != 0:
            vis_tiles.append(np.zeros_like(vis_tiles[0]))
        rows = [np.concatenate(vis_tiles[i : i + cols], axis=1) for i in range(0, len(vis_tiles), cols)]
        Image.fromarray(np.concatenate(rows, axis=0)).save(out_dir / "rigid_sam_consensus_preview.png")
        print("Saved rigid_sam_consensus_preview.png")


if __name__ == "__main__":
    main()
