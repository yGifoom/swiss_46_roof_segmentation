"""Overlapping weighted sliding-window and multi-scale inference + metrics for Mask2FormerRoofModel."""
from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from .dataset import IMAGENET_MEAN, IMAGENET_STD, compute_outer_perimeter


def feather_window(height: int, width: int) -> np.ndarray:
    """Strictly positive 2D raised-cosine (Hann) blend window that downweights patch borders."""
    ty = np.linspace(0.0, 1.0, height, dtype=np.float32) if height > 1 else np.ones(1, dtype=np.float32)
    tx = np.linspace(0.0, 1.0, width, dtype=np.float32) if width > 1 else np.ones(1, dtype=np.float32)
    wy = 0.5 - 0.5 * np.cos(2.0 * np.pi * ty) + 0.05
    wx = 0.5 - 0.5 * np.cos(2.0 * np.pi * tx) + 0.05
    return wy[:, None] * wx[None, :]


def tile_positions(total: int, tile: int, stride: int) -> list[int]:
    if total <= tile:
        return [0]
    pos = list(range(0, total - tile, stride))
    if not pos or pos[-1] != total - tile:
        pos.append(total - tile)
    return pos


@torch.no_grad()
def _predict_batch(
    model: torch.nn.Module,
    patches_rgb: list[np.ndarray],
    device: torch.device,
    use_amp: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw_list = [(p.astype(np.float32) / 255.0).transpose(2, 0, 1) for p in patches_rgb]
    raw_np = np.stack(raw_list, axis=0)
    norm_np = (raw_np - IMAGENET_MEAN[None]) / IMAGENET_STD[None]
    raw_t = torch.from_numpy(raw_np).to(device, non_blocking=True)
    pix_t = torch.from_numpy(norm_np).to(device, non_blocking=True)

    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp and device.type == "cuda"):
        out = model(pixel_values=pix_t, raw_image=raw_t)

    roof_p = torch.sigmoid(out["roof_logits"].float())[:, 0].cpu().numpy()
    perim_p = torch.sigmoid(out["perimeter_logits"].float())[:, 0].cpu().numpy()
    dist_p = torch.sigmoid(out["dist_logits"].float())[:, 0].cpu().numpy()
    return roof_p, perim_p, dist_p


@torch.no_grad()
def predict_sliding_window(
    model: torch.nn.Module,
    img_rgb: np.ndarray,
    patch_size: int = 512,
    overlap: float = 0.5,
    canvas_hw: tuple[int, int] | None = None,
    device: torch.device | str = "cuda",
    batch_size: int = 8,
    weighted: bool = True,
    use_amp: bool = True,
) -> dict[str, np.ndarray]:
    """Run overlapping sliding-window inference with raised-cosine center weighting."""
    dev = torch.device(device)
    if canvas_hw is not None and img_rgb.shape[:2] != canvas_hw:
        interp = cv2.INTER_AREA if canvas_hw[0] < img_rgb.shape[0] else cv2.INTER_LINEAR
        work = cv2.resize(img_rgb, (canvas_hw[1], canvas_hw[0]), interpolation=interp)
    else:
        work = img_rgb

    H, W = work.shape[:2]
    pad_h = max(0, patch_size - H)
    pad_w = max(0, patch_size - W)
    if pad_h > 0 or pad_w > 0:
        work_p = cv2.copyMakeBorder(work, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
    else:
        work_p = work

    Hp, Wp = work_p.shape[:2]
    stride = max(1, int(round(patch_size * (1.0 - overlap))))
    ys = tile_positions(Hp, patch_size, stride)
    xs = tile_positions(Wp, patch_size, stride)
    win = feather_window(patch_size, patch_size) if weighted else np.ones((patch_size, patch_size), dtype=np.float32)

    patches, coords = [], []
    for y in ys:
        for x in xs:
            patches.append(work_p[y : y + patch_size, x : x + patch_size])
            coords.append((y, x))

    acc_roof = np.zeros((Hp, Wp), dtype=np.float32)
    acc_perim = np.zeros((Hp, Wp), dtype=np.float32)
    acc_dist = np.zeros((Hp, Wp), dtype=np.float32)
    acc_w = np.zeros((Hp, Wp), dtype=np.float32)

    for start in range(0, len(patches), batch_size):
        rp, pp, dp = _predict_batch(model, patches[start : start + batch_size], dev, use_amp=use_amp)
        for (y, x), r_i, p_i, d_i in zip(coords[start : start + batch_size], rp, pp, dp):
            acc_roof[y : y + patch_size, x : x + patch_size] += r_i * win
            acc_perim[y : y + patch_size, x : x + patch_size] += p_i * win
            acc_dist[y : y + patch_size, x : x + patch_size] += d_i * win
            acc_w[y : y + patch_size, x : x + patch_size] += win

    denom = np.maximum(acc_w, 1e-6)
    return {
        "roof_prob": (acc_roof / denom)[:H, :W],
        "perimeter_prob": (acc_perim / denom)[:H, :W],
        "dist_prob": (acc_dist / denom)[:H, :W],
    }


@torch.no_grad()
def predict_multiscale(
    model: torch.nn.Module,
    img_rgb: np.ndarray,
    scales: Sequence[float] = (1.0, 1.5),
    scale_weights: Sequence[float] | None = None,
    base_hw: tuple[int, int] | None = None,
    patch_size: int = 512,
    overlap: float = 0.5,
    tta: bool = False,
    device: torch.device | str = "cuda",
    batch_size: int = 8,
    weighted: bool = True,
) -> dict[str, np.ndarray]:
    """Multi-scale overlapping weighted fusion (combines global context + local detail)."""
    H0, W0 = base_hw if base_hw is not None else img_rgb.shape[:2]
    weights = list(scale_weights) if scale_weights is not None else [1.0] * len(scales)
    w_sum = sum(weights)
    weights = [w / w_sum for w in weights]

    out_roof = np.zeros((H0, W0), dtype=np.float32)
    out_perim = np.zeros((H0, W0), dtype=np.float32)
    out_dist = np.zeros((H0, W0), dtype=np.float32)

    transforms = [(lambda x: x, lambda x: x)]
    if tta:
        transforms.extend([
            (lambda x: np.ascontiguousarray(x[:, ::-1]), lambda x: np.ascontiguousarray(x[:, ::-1])),
            (lambda x: np.ascontiguousarray(x[::-1, :]), lambda x: np.ascontiguousarray(x[::-1, :])),
            (lambda x: np.ascontiguousarray(np.rot90(x, 1)), lambda x: np.ascontiguousarray(np.rot90(x, 3))),
        ])

    for s, sw in zip(scales, weights):
        ch, cw = max(32, int(round(H0 * s))), max(32, int(round(W0 * s)))
        r_s = np.zeros((H0, W0), dtype=np.float32)
        p_s = np.zeros((H0, W0), dtype=np.float32)
        d_s = np.zeros((H0, W0), dtype=np.float32)
        for fwd, inv in transforms:
            im_t = fwd(img_rgb)
            th, tw = (cw, ch) if (im_t.shape[0] != img_rgb.shape[0] and H0 != W0) else (ch, cw)
            pred = predict_sliding_window(
                model, im_t, patch_size=patch_size, overlap=overlap,
                canvas_hw=(th, tw), device=device, batch_size=batch_size, weighted=weighted,
            )
            r_inv = inv(pred["roof_prob"])
            p_inv = inv(pred["perimeter_prob"])
            d_inv = inv(pred["dist_prob"])
            if r_inv.shape != (H0, W0):
                r_inv = cv2.resize(r_inv, (W0, H0), interpolation=cv2.INTER_LINEAR)
                p_inv = cv2.resize(p_inv, (W0, H0), interpolation=cv2.INTER_LINEAR)
                d_inv = cv2.resize(d_inv, (W0, H0), interpolation=cv2.INTER_LINEAR)
            r_s += r_inv
            p_s += p_inv
            d_s += d_inv
        n_t = float(len(transforms))
        out_roof += sw * (r_s / n_t)
        out_perim += sw * (p_s / n_t)
        out_dist += sw * (d_s / n_t)

    return {"roof_prob": out_roof, "perimeter_prob": out_perim, "dist_prob": out_dist}


class RoofMetricsAccumulator:
    """Accumulates Pixel IoU/Dice, Boundary-Band IoU, 2-px-Tolerance IoU, Outer-Perimeter F1, and Instance F1."""

    def __init__(self, min_inst_area: int = 24, match_iou_thr: float = 0.5, tol_px: int = 2):
        self.min_inst_area = int(min_inst_area)
        self.match_iou_thr = float(match_iou_thr)
        self.tol_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol_px + 1, 2 * tol_px + 1))
        self.band_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self.reset()

    def reset(self):
        self.inter = 0.0
        self.union = 0.0
        self.pred_sum = 0.0
        self.gt_sum = 0.0
        self.b_inter = 0.0
        self.b_union = 0.0
        self.tol_inter = 0.0
        self.tol_union = 0.0
        self.perim_tp = 0.0
        self.perim_fp = 0.0
        self.perim_fn = 0.0
        self.true_inst = 0
        self.pred_inst = 0
        self.matched_inst = 0

    def update(self, pred_roof: np.ndarray, gt_roof: np.ndarray, pred_perim: np.ndarray | None = None):
        p = pred_roof.astype(bool)
        g = gt_roof.astype(bool)
        self.inter += float((p & g).sum())
        self.union += float((p | g).sum())
        self.pred_sum += float(p.sum())
        self.gt_sum += float(g.sum())

        # Boundary-band IoU (within 3px of GT outer perimeter)
        gt_cnt = compute_outer_perimeter(g, thickness=3) > 0
        b_band = cv2.dilate(gt_cnt.astype(np.uint8), self.band_k) > 0
        self.b_inter += float((p & g & b_band).sum())
        self.b_union += float(((p | g) & b_band).sum())

        # 2-px parallax-tolerant IoU (pred within 2px of GT counts as TP; GT within 2px of pred counts as covered)
        g_dil = cv2.dilate(g.astype(np.uint8), self.tol_k) > 0
        p_dil = cv2.dilate(p.astype(np.uint8), self.tol_k) > 0
        tp_p = (p & g_dil).sum()
        tp_g = (g & p_dil).sum()
        fp_tol = (p & (~g_dil)).sum()
        fn_tol = (g & (~p_dil)).sum()
        tp_sym = 0.5 * (tp_p + tp_g)
        self.tol_inter += float(tp_sym)
        self.tol_union += float(tp_sym + fp_tol + fn_tol)

        # Outer-perimeter F1 (within 1-px dilation tolerance for crisp boundary alignment)
        if pred_perim is not None:
            pp = pred_perim.astype(bool)
            self.perim_tp += float((pp & gt_cnt).sum())
            self.perim_fp += float((pp & (~gt_cnt)).sum())
            self.perim_fn += float(((~pp) & gt_cnt).sum())

        # Building instance precision/recall/F1 (1-to-1 Hungarian matching at IoU >= match_iou_thr)
        np_cc, p_cc, p_st, _ = cv2.connectedComponentsWithStats(p.astype(np.uint8), connectivity=8)
        ng_cc, g_cc, g_st, _ = cv2.connectedComponentsWithStats(g.astype(np.uint8), connectivity=8)
        p_ids = [c for c in range(1, np_cc) if p_st[c, cv2.CC_STAT_AREA] >= self.min_inst_area]
        g_ids = [c for c in range(1, ng_cc) if g_st[c, cv2.CC_STAT_AREA] >= self.min_inst_area]
        self.pred_inst += len(p_ids)
        self.true_inst += len(g_ids)
        if p_ids and g_ids:
            iou_mat = np.zeros((len(p_ids), len(g_ids)), dtype=np.float32)
            for i, pid in enumerate(p_ids):
                pm = (p_cc == pid)
                for j, gid in enumerate(g_ids):
                    gm = (g_cc == gid)
                    inter = float((pm & gm).sum())
                    if inter > 0:
                        union = float((pm | gm).sum())
                        iou_mat[i, j] = inter / union
            row_ind, col_ind = linear_sum_assignment(-iou_mat)
            self.matched_inst += int(sum(iou_mat[r, c] >= self.match_iou_thr for r, c in zip(row_ind, col_ind)))

    def compute(self) -> dict[str, float]:
        iou = self.inter / max(1.0, self.union)
        dice = 2.0 * self.inter / max(1.0, self.pred_sum + self.gt_sum)
        b_iou = self.b_inter / max(1.0, self.b_union)
        tol_iou = self.tol_inter / max(1.0, self.tol_union)
        p_f1 = 2.0 * self.perim_tp / max(1.0, 2.0 * self.perim_tp + self.perim_fp + self.perim_fn)
        prec = self.matched_inst / max(1, self.pred_inst)
        rec = self.matched_inst / max(1, self.true_inst)
        f1 = 2.0 * prec * rec / max(1e-8, prec + rec)
        return {
            "pixel_iou": iou,
            "pixel_dice": dice,
            "boundary_iou": b_iou,
            "tol2px_iou": tol_iou,
            "perimeter_f1": p_f1,
            "inst_precision": prec,
            "inst_recall": rec,
            "inst_f1": f1,
            "true_buildings": self.true_inst,
            "pred_buildings": self.pred_inst,
            "matched_buildings": self.matched_inst,
        }
