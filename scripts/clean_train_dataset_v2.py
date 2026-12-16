"""Production non-destructive SWISSIMAGE 20,000 train dataset cleaner (Rigid-SAM + Run 1 Teacher + swisstopo LiDAR nDSM).

Never modifies swissimage_20000/. Writes brand-new cleaned labels + ignore masks + metadata to --output-dir:
  - <output-dir>/labels/<basename>.png       : uint8 0/1/2 (0=bg, 1=4px-contour, 2=interior)
  - <output-dir>/ignore_masks/<basename>.png : uint8 (0=valid, 1=removed_ghost, 2=verified_missing_roof)
  - <output-dir>/cleaning_metadata.jsonl     : per-image diagnostics (shifts, ghosts, missing, nDSM)
  - <output-dir>/cleaning_stats.json         : aggregate summary
  - <output-dir>/cleaning_preview.png        : 20-tile visual QA collage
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
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import rasterio
import torch
from PIL import Image
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds
from segment_anything import SamPredictor, sam_model_registry

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from roof_segmentation.mask2former_pipeline import Mask2FormerRoofModel, predict_sliding_window

cv2.setNumThreads(0)


def encode_012(roof_u8: np.ndarray, k5: np.ndarray) -> np.ndarray:
    out = np.zeros_like(roof_u8, dtype=np.uint8)
    if roof_u8.max() == 0:
        return out
    dil = cv2.dilate(roof_u8, k5) > 0
    ero = cv2.erode(roof_u8, k5) > 0
    out[ero] = 2
    out[dil & (~ero)] = 1
    return out


def contour_gradient_score(mask_u8: np.ndarray, gmag: np.ndarray, k3: np.ndarray) -> float:
    ring = (cv2.dilate(mask_u8, k3) > 0) ^ (cv2.erode(mask_u8, k3) > 0)
    if ring.sum() < 8:
        return 0.0
    return float(gmag[ring].mean())


def shift_mask(mask: np.ndarray, dy: int, dx: int) -> np.ndarray:
    H, W = mask.shape
    out = np.zeros_like(mask)
    ys0, ys1 = max(0, -dy), min(H, H - dy)
    xs0, xs1 = max(0, -dx), min(W, W - dx)
    yd0, yd1 = max(0, dy), min(H, H + dy)
    xd0, xd1 = max(0, dx), min(W, W + dx)
    if ys1 > ys0 and xs1 > xs0:
        out[yd0:yd1, xd0:xd1] = mask[ys0:ys1, xs0:xs1]
    return out


def find_optimal_rigid_shift(gt_bool: np.ndarray, target_bool: np.ndarray, max_shift: int = 14) -> tuple[int, int, float]:
    ys, xs = np.where(gt_bool | target_bool)
    if len(ys) == 0:
        return 0, 0, 0.0
    H, W = gt_bool.shape
    y0, y1 = max(0, int(ys.min()) - max_shift - 2), min(H, int(ys.max()) + max_shift + 3)
    x0, x1 = max(0, int(xs.min()) - max_shift - 2), min(W, int(xs.max()) + max_shift + 3)
    g_sub = gt_bool[y0:y1, x0:x1]
    t_sub = target_bool[y0:y1, x0:x1]

    best_dy, best_dx = 0, 0
    best_iou = float((g_sub & t_sub).sum()) / max(1.0, float((g_sub | t_sub).sum()))
    for dy in range(-max_shift, max_shift + 1, 2):
        for dx in range(-max_shift, max_shift + 1, 2):
            s = shift_mask(g_sub, dy, dx)
            inter = float((s & t_sub).sum())
            if inter == 0:
                continue
            iou = inter / max(1.0, float((s | t_sub).sum()))
            if iou > best_iou:
                best_iou, best_dy, best_dx = iou, dy, dx
    c_dy, c_dx = best_dy, best_dx
    for dy in range(max(-max_shift, c_dy - 2), min(max_shift, c_dy + 2) + 1):
        for dx in range(max(-max_shift, c_dx - 2), min(max_shift, c_dx + 2) + 1):
            s = shift_mask(g_sub, dy, dx)
            inter = float((s & t_sub).sum())
            if inter == 0:
                continue
            iou = inter / max(1.0, float((s | t_sub).sum()))
            if iou > best_iou:
                best_iou, best_dy, best_dx = iou, dy, dx
    return best_dy, best_dx, best_iou


def sample_fixed_prompts(
    comp_mask: np.ndarray,
    raw_lbl: np.ndarray,
    full_fg: np.ndarray,
    box_pad: int = 14,
    n_pos: int = 4,
    n_neg: int = 6,
) -> tuple[list[int], list[list[int]], list[int]]:
    """Fixed-length (n_pos + n_neg) multi-point prompts so all buildings on a tile batch in ONE SAM GPU call!"""
    H, W = comp_mask.shape
    ys, xs = np.where(comp_mask)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    box = [max(0, x0 - box_pad), max(0, y0 - box_pad), min(W - 1, x1 + box_pad), min(H - 1, y1 + box_pad)]

    pos_pts: list[list[int]] = []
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
        pos_pts.append([int(px), int(py)])

    if len(pos_pts) < n_pos:
        dt_all = cv2.distanceTransform(comp_mask.astype(np.uint8), cv2.DIST_L2, 3)
        if not pos_pts:
            py, px = np.unravel_index(int(np.argmax(dt_all)), dt_all.shape)
            pos_pts.append([int(px), int(py)])
        cy_a, cx_a = np.where(dt_all >= max(1.5, 0.35 * dt_all.max()))
        if len(cy_a) > 0:
            idxs = np.linspace(0, len(cy_a) - 1, n_pos - len(pos_pts) + 2, dtype=int)[1:-1]
            for ki in idxs:
                pos_pts.append([int(cx_a[ki]), int(cy_a[ki])])
        while len(pos_pts) < n_pos:
            pos_pts.append(pos_pts[0])

    # Negative outer ring
    k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    k_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (37, 37))
    ring_neg = (cv2.dilate(comp_mask.astype(np.uint8), k_out) > 0) & (cv2.dilate(full_fg.astype(np.uint8), k_in) == 0)
    ny, nx = np.where(ring_neg)
    neg_pts: list[list[int]] = []
    neg_lbls: list[int] = []
    if len(ny) > 0:
        cy, cx = float(ys.mean()), float(xs.mean())
        order = np.argsort(np.arctan2(ny - cy, nx - cx))
        idxs = np.linspace(0, len(order) - 1, min(n_neg, len(order)), dtype=int)
        for oi in order[idxs]:
            neg_pts.append([int(nx[oi]), int(ny[oi])])
            neg_lbls.append(0)
    # Pad missing neg slots with SAM ignore label (-1)
    while len(neg_pts) < n_neg:
        neg_pts.append([0, 0])
        neg_lbls.append(-1)

    return box, pos_pts[:n_pos] + neg_pts[:n_neg], [1] * n_pos + neg_lbls[:n_neg]


class SwisstopoNDSMFetcher:
    """Thread-safe swisstopo COG nDSM (swissSURFACE3D - swissALTI3D) windowed reader."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self._lock = threading.Lock()
        self._stac_cache: dict = {}

    def _stac_urls(self, collection: str, bounds_lv95: list[float]) -> list[str]:
        e0, n0, e1, n1 = bounds_lv95
        key = (collection, int(e0 // 1000), int(n0 // 1000), int(e1 // 1000), int(n1 // 1000))
        with self._lock:
            if key in self._stac_cache:
                return self._stac_cache[key]
        w, s, e, n = transform_bounds("EPSG:2056", "EPSG:4326", e0, n0, e1, n1)
        url = f"https://data.geo.admin.ch/api/stac/v0.9/collections/{collection}/items?bbox={w:.6f},{s:.6f},{e:.6f},{n:.6f}&limit=10"
        with urllib.request.urlopen(url, timeout=15) as resp:
            data = json.loads(resp.read().decode())
        by_tile: dict[str, tuple[str, str]] = {}
        for feat in data.get("features", []):
            fid = feat["id"]
            parts = fid.split("_")
            yr = parts[1] if len(parts) >= 3 else "0000"
            tile_xy = parts[2] if len(parts) >= 3 else fid
            for ak, av in feat.get("assets", {}).items():
                if ak.endswith(".tif") and "_0.5_2056_" in ak:
                    if tile_xy not in by_tile or yr > by_tile[tile_xy][0]:
                        by_tile[tile_xy] = (yr, av["href"])
                    break
        urls = [v[1] for v in by_tile.values()]
        with self._lock:
            self._stac_cache[key] = urls
        return urls

    @staticmethod
    def _read_window(urls: list[str], bounds_lv95: list[float], out_shape=(154, 154)) -> np.ndarray | None:
        if not urls:
            return None
        e0, n0, e1, n1 = bounds_lv95
        out = np.full(out_shape, np.nan, dtype=np.float32)
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"):
            for u in urls:
                with rasterio.open(u) as src:
                    win = from_bounds(e0, n0, e1, n1, transform=src.transform)
                    arr = src.read(
                        1, window=win, out_shape=out_shape, boundless=True,
                        fill_value=np.nan, resampling=rasterio.enums.Resampling.bilinear,
                    ).astype(np.float32)
                    if src.nodata is not None:
                        arr[arr == src.nodata] = np.nan
                    arr[arr < -1000] = np.nan
                    fill = np.isnan(out) & (~np.isnan(arr))
                    out[fill] = arr[fill]
        return out

    def fetch(self, bounds_lv95: list[float]) -> np.ndarray | None:
        if not self.enabled:
            return None
        try:
            dsm_u = self._stac_urls("ch.swisstopo.swisssurface3d-raster", bounds_lv95)
            dtm_u = self._stac_urls("ch.swisstopo.swissalti3d", bounds_lv95)
            dsm = self._read_window(dsm_u, bounds_lv95, (154, 154))
            dtm = self._read_window(dtm_u, bounds_lv95, (154, 154))
            if dsm is None or dtm is None or np.isnan(dsm).mean() > 0.15 or np.isnan(dtm).mean() > 0.15:
                return None
            return np.nan_to_num(dsm - dtm, nan=0.0).astype(np.float32)
        except Exception:
            return None


def parse_args():
    p = argparse.ArgumentParser(description="Non-destructive SWISSIMAGE 20,000 train cleaner (Rigid-SAM + Run1 + nDSM)")
    p.add_argument("--manifest", default="/rcp-scratch/students/giovanni_matteo_emma/swissimage_20000/manifest.jsonl")
    p.add_argument("--run1-ckpt", default="/rcp-scratch/students/giovanni_matteo_emma/.santanto/runs/m2f_ms_perim_layer1/best.pt")
    p.add_argument("--sam-ckpt", default="/rcp-scratch/students/giovanni_matteo_emma/.santanto/models/sam_vit_b_01ec64.pth")
    p.add_argument("--output-dir", required=True, help="Fresh output directory (never overwrites swissimage_20000)")
    p.add_argument("--use-ndsm", action="store_true", default=True)
    p.add_argument("--no-ndsm", dest="use_ndsm", action="store_false")
    p.add_argument("--io-workers", type=int, default=8)
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--preview-count", type=int, default=20)
    p.add_argument("--reverse", action="store_true", help="Process train tiles in reverse order to pair with a forward worker")
    return p.parse_args()


def main():
    args = parse_args()
    manifest_path = Path(args.manifest)
    data_root = manifest_path.parent
    out_dir = Path(args.output_dir)

    # Hard safety guard: never write inside swissimage_20000
    if data_root.resolve() in out_dir.resolve().parents or out_dir.resolve() == data_root.resolve():
        raise RuntimeError(f"Refusing to write inside source dataset {data_root}!")

    lbl_dir = out_dir / "labels"
    ign_dir = out_dir / "ignore_masks"
    lbl_dir.mkdir(parents=True, exist_ok=True)
    ign_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "cleaning_metadata.jsonl"

    train_recs = [json.loads(l) for l in open(manifest_path) if '"train"' in l]
    if args.max_samples is not None:
        train_recs = train_recs[: args.max_samples]
    if args.reverse:
        train_recs = list(reversed(train_recs))

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Cleaning {len(train_recs)} train tiles -> {out_dir} (GPU={os.environ.get('CUDA_VISIBLE_DEVICES')}, nDSM={args.use_ndsm})", flush=True)

    ck = torch.load(args.run1_ckpt, map_location=device, weights_only=False)
    teacher = Mask2FormerRoofModel(pretrained_name=ck["args"]["pretrained"]).to(device)
    teacher.load_state_dict(ck["model"], strict=True)
    teacher.eval()

    sam = sam_model_registry["vit_b"](checkpoint=args.sam_ckpt).to(device)
    sam.eval()
    predictor = SamPredictor(sam)

    ndsm_fetcher = SwisstopoNDSMFetcher(enabled=args.use_ndsm)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    stats = {
        "total_images": len(train_recs),
        "skipped_existing": 0,
        "ndsm_fetched": 0,
        "changed_images": 0,
        "total_buildings": 0,
        "rigid_snapped": 0,
        "ghost_removed": 0,
        "missing_flagged": 0,
        "shifts_m_sum": 0.0,
        "grad_before_sum": 0.0,
        "grad_after_sum": 0.0,
    }
    preview_tiles = []

    def prefetch(rec):
        bn = rec["basename"]
        lp_out = lbl_dir / f"{bn}.png"
        ip_out = ign_dir / f"{bn}.png"
        if lp_out.exists() and ip_out.exists():
            return bn, None, None, None, lp_out, ip_out
        im = np.array(Image.open(data_root / rec["image_path"]).convert("RGB"))
        lb = np.array(Image.open(data_root / rec["label_path"]))
        ndsm_lo = ndsm_fetcher.fetch(rec["bounds_lv95"])
        return bn, im, lb, ndsm_lo, lp_out, ip_out

    t0 = time.time()
    meta_f = open(meta_path, "a")
    try:
        with ThreadPoolExecutor(max_workers=args.io_workers) as pool:
            for idx, (bn, im, lb, ndsm_lo, lp_out, ip_out) in enumerate(pool.map(prefetch, train_recs), start=1):
                if im is None:
                    stats["skipped_existing"] += 1
                    continue

                H, W = lb.shape
                fg = (lb > 0).astype(np.uint8)
                ndsm = cv2.resize(ndsm_lo, (W, H), interpolation=cv2.INTER_LINEAR) if ndsm_lo is not None else None
                if ndsm is not None:
                    stats["ndsm_fetched"] += 1

                # 1. Run 1 clean-2026 teacher probability (single 512x512 pass -> 768x768)
                t_out = predict_sliding_window(teacher, im, patch_size=512, overlap=0.5, canvas_hw=(512, 512), device=device)
                p_run1 = cv2.resize(t_out["roof_prob"], (W, H), interpolation=cv2.INTER_LINEAR)

                gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32)
                gmag = np.sqrt(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) ** 2)
                R, G, B = im[:, :, 0].astype(np.int16), im[:, :, 1].astype(np.int16), im[:, :, 2].astype(np.int16)
                is_veg = ((2 * G - R - B) > 25) & (G > 45)

                n_cc, cc_map, cc_st, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
                boxes, pts_all, lbls_all, comp_ids = [], [], [], []
                rigid_fg = np.zeros_like(fg)
                ignore_mask = np.zeros((H, W), dtype=np.uint8)

                for c in range(1, n_cc):
                    area = int(cc_st[c, cv2.CC_STAT_AREA])
                    gt_bool = (cc_map == c)
                    if area < 120:
                        rigid_fg[gt_bool] = 1
                        continue
                    box, pts, plbls = sample_fixed_prompts(gt_bool, lb, fg, box_pad=14, n_pos=4, n_neg=6)
                    boxes.append(box)
                    pts_all.append(pts)
                    lbls_all.append(plbls)
                    comp_ids.append((c, area))

                stats["total_buildings"] += len(comp_ids)
                img_snaps, img_ghosts, img_missing = 0, 0, 0
                img_shifts = []

                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                    predictor.set_image(im)
                    sam_masks_np = None
                    if comp_ids:
                        boxes_t = torch.tensor(boxes, dtype=torch.float32, device=device)
                        pts_t = torch.tensor(pts_all, dtype=torch.float32, device=device)
                        lbls_t = torch.tensor(lbls_all, dtype=torch.int64, device=device)
                        tr_boxes = predictor.transform.apply_boxes_torch(boxes_t, (H, W))
                        tr_pts = predictor.transform.apply_coords_torch(pts_t, (H, W))
                        m_pred, _, _ = predictor.predict_torch(
                            point_coords=tr_pts, point_labels=lbls_t, boxes=tr_boxes, multimask_output=True
                        )
                        sam_masks_np = m_pred.cpu().numpy()  # [N, 3, H, W]

                for i, (c, area) in enumerate(comp_ids):
                    gt_bool = (cc_map == c)
                    p_mean = float(p_run1[gt_bool].mean())
                    veg_f = float(is_veg[gt_bool].mean())
                    ndsm_p80 = float(np.percentile(ndsm[gt_bool], 80)) if ndsm is not None else None

                    best_sam, best_sam_iou = None, 0.0
                    for m_i in range(3):
                        cand = sam_masks_np[i, m_i].astype(bool)
                        inter = float((cand & gt_bool).sum())
                        iou_gt = inter / max(1.0, float((cand | gt_bool).sum()))
                        if iou_gt > best_sam_iou:
                            best_sam_iou = iou_gt
                            best_sam = cand

                    # 1. Zero-leak ghost removal: Run 1 MUST agree (<0.20) AND corroborated by nDSM/veg/SAM
                    is_flat = (ndsm_p80 is not None) and (ndsm_p80 < 1.5)
                    if p_mean < 0.20 and (is_flat or veg_f > 0.35 or best_sam_iou < 0.40):
                        stats["ghost_removed"] += 1
                        img_ghosts += 1
                        ignore_mask[gt_bool] = 1
                        continue

                    # 2. Rigid-translation-first parallax snapping
                    cons = (best_sam & (p_run1 >= 0.35)) if best_sam is not None else (p_run1 >= 0.5)
                    if cons.sum() < 0.5 * area and best_sam is not None:
                        cons = best_sam
                    dy, dx, shift_iou = find_optimal_rigid_shift(gt_bool, cons, max_shift=14)
                    shift_dist = (dy * dy + dx * dx) ** 0.5
                    g0 = contour_gradient_score(gt_bool.astype(np.uint8), gmag, k3)

                    if shift_dist >= 2.0 and shift_iou >= 0.72:
                        shifted = shift_mask(gt_bool, dy, dx)
                        g_sh = contour_gradient_score(shifted.astype(np.uint8), gmag, k3)
                        if g_sh >= g0 * 1.05 and float(p_run1[shifted].mean()) >= 0.55:
                            rigid_fg[shifted] = 1
                            stats["rigid_snapped"] += 1
                            stats["shifts_m_sum"] += shift_dist * 0.1
                            stats["grad_before_sum"] += g0
                            stats["grad_after_sum"] += g_sh
                            img_snaps += 1
                            img_shifts.append(round(shift_dist * 0.1, 2))
                            continue

                    rigid_fg[gt_bool] = 1

                # 3. Missing unlabeled building flagging (Run1 >= 0.85 + SAM IoU >= 0.65 + nDSM >= 1.8m if avail)
                gt_dil = cv2.dilate(fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))) > 0
                miss_cand = ((p_run1 >= 0.85) & (~gt_dil)).astype(np.uint8)
                nm, m_cc, m_st, _ = cv2.connectedComponentsWithStats(miss_cand, connectivity=8)
                miss_boxes, miss_pts, miss_masks = [], [], []
                for mc in range(1, nm):
                    if int(m_st[mc, cv2.CC_STAT_AREA]) < 200:
                        continue
                    mm = (m_cc == mc)
                    if float(is_veg[mm].mean()) > 0.25:
                        continue
                    if ndsm is not None and float(np.median(ndsm[mm])) < 1.8:
                        continue
                    ys, xs = np.where(mm)
                    miss_boxes.append([max(0, int(xs.min()) - 8), max(0, int(ys.min()) - 8), min(W - 1, int(xs.max()) + 8), min(H - 1, int(ys.max()) + 8)])
                    dt_m = cv2.distanceTransform(mm.astype(np.uint8), cv2.DIST_L2, 3)
                    py, px = np.unravel_index(int(np.argmax(dt_m)), dt_m.shape)
                    miss_pts.append([[int(px), int(py)]])
                    miss_masks.append(mm)

                if miss_masks:
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                        mb_t = torch.tensor(miss_boxes, dtype=torch.float32, device=device)
                        mp_t = torch.tensor(miss_pts, dtype=torch.float32, device=device)
                        ml_t = torch.ones((len(miss_pts), 1), dtype=torch.int64, device=device)
                        sm_pred, _, _ = predictor.predict_torch(
                            point_coords=predictor.transform.apply_coords_torch(mp_t, (H, W)),
                            point_labels=ml_t,
                            boxes=predictor.transform.apply_boxes_torch(mb_t, (H, W)),
                            multimask_output=True,
                        )
                    sm_np = sm_pred.cpu().numpy()
                    for mi, mm in enumerate(miss_masks):
                        best_m_iou = max(
                            float((sm_np[mi, k].astype(bool) & mm).sum()) / max(1.0, float((sm_np[mi, k].astype(bool) | mm).sum()))
                            for k in range(3)
                        )
                        if best_m_iou >= 0.65:
                            ignore_mask[mm] = 2
                            stats["missing_flagged"] += 1
                            img_missing += 1

                changed = (img_snaps > 0) or (img_ghosts > 0) or (img_missing > 0)
                if changed:
                    stats["changed_images"] += 1
                    out_lbl = encode_012(rigid_fg, k5)
                else:
                    out_lbl = lb

                tmp_l = lp_out.with_suffix(".tmp.png")
                tmp_i = ip_out.with_suffix(".tmp.png")
                Image.fromarray(out_lbl).save(tmp_l)
                Image.fromarray(ignore_mask).save(tmp_i)
                os.replace(tmp_l, lp_out)
                os.replace(tmp_i, ip_out)

                meta_f.write(json.dumps({
                    "basename": bn,
                    "ndsm_ok": ndsm is not None,
                    "snaps": img_snaps,
                    "ghosts": img_ghosts,
                    "missing": img_missing,
                    "shifts_m": img_shifts,
                }) + "\n")

                if changed and len(preview_tiles) < args.preview_count:
                    ov = im.copy()
                    orig_r = (cv2.dilate(fg, k3) > 0) ^ (cv2.erode(fg, k3) > 0)
                    new_r = (cv2.dilate(rigid_fg, k3) > 0) ^ (cv2.erode(rigid_fg, k3) > 0)
                    ov[orig_r] = [255, 220, 0]
                    ov[new_r] = [0, 255, 255]
                    if (ignore_mask == 1).any():
                        gr = (cv2.dilate((ignore_mask == 1).astype(np.uint8), k3) > 0) ^ (cv2.erode((ignore_mask == 1).astype(np.uint8), k3) > 0)
                        ov[gr] = [255, 40, 40]
                    if (ignore_mask == 2).any():
                        mr = (cv2.dilate((ignore_mask == 2).astype(np.uint8), k3) > 0) ^ (cv2.erode((ignore_mask == 2).astype(np.uint8), k3) > 0)
                        ov[mr] = [255, 0, 255]
                    preview_tiles.append(cv2.resize(ov, (384, 384), interpolation=cv2.INTER_AREA))

                if idx % 250 == 0 or idx == len(train_recs):
                    elapsed = time.time() - t0
                    done_now = idx - stats["skipped_existing"]
                    rate = done_now / max(1e-3, elapsed)
                    eta_m = (len(train_recs) - idx) / max(1e-3, rate) / 60.0
                    print(
                        f"[{idx}/{len(train_recs)}] {rate:.2f} img/s | ETA {eta_m:.1f}m | "
                        f"ndsm={stats['ndsm_fetched']} snaps={stats['rigid_snapped']}/{stats['total_buildings']} "
                        f"ghosts={stats['ghost_removed']} missing={stats['missing_flagged']}",
                        flush=True,
                    )
                    meta_f.flush()
    finally:
        meta_f.close()

    n_sn = max(1, stats["rigid_snapped"])
    final_stats = {
        **stats,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "rigid_snap_rate": round(stats["rigid_snapped"] / max(1, stats["total_buildings"]), 4),
        "mean_shift_m": round(stats["shifts_m_sum"] / n_sn, 3),
        "mean_grad_before": round(stats["grad_before_sum"] / n_sn, 2),
        "mean_grad_after": round(stats["grad_after_sum"] / n_sn, 2),
    }
    (out_dir / "cleaning_stats.json").write_text(json.dumps(final_stats, indent=2))
    if preview_tiles:
        cols = 4
        while len(preview_tiles) % cols != 0:
            preview_tiles.append(np.zeros_like(preview_tiles[0]))
        rows = [np.concatenate(preview_tiles[i : i + cols], axis=1) for i in range(0, len(preview_tiles), cols)]
        Image.fromarray(np.concatenate(rows, axis=0)).save(out_dir / "cleaning_preview.png")
    print("CLEANING COMPLETE:", json.dumps(final_stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
