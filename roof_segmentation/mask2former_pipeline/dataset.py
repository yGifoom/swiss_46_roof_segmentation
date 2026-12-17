"""Multi-scale, outer-perimeter-aware, noise-robust dataset for Mask2Former roof segmentation on SWISSIMAGE 20,000."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
FILM_GRAY_WEIGHTS = np.array([0.061, 0.2328, 0.7062], dtype=np.float32)

InstanceMode = Literal["merged", "separate_facets"]
DegradeMode = Literal["1946rand", "mixed", "clean"]


def compute_outer_perimeter(roof_mask: np.ndarray, thickness: int = 3) -> np.ndarray:
    """Extract crisp outer building perimeter strictly between roof and background."""
    m = (roof_mask > 0).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thickness, thickness))
    dil = cv2.dilate(m, k)
    ero = cv2.erode(m, k)
    return ((dil > 0) ^ (ero > 0)).astype(np.float32)


def compute_interior_distance(roof_mask: np.ndarray, max_dist_px: float = 12.0) -> np.ndarray:
    """Normalized Euclidean distance inside roofs to the nearest background pixel, in [0, 1]."""
    m = (roof_mask > 0).astype(np.uint8)
    if m.max() == 0:
        return np.zeros_like(m, dtype=np.float32)
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    return np.clip(dt / float(max_dist_px), 0.0, 1.0).astype(np.float32)


def build_layer1_noise_maps(
    img_rgb_clean: np.ndarray,
    lbl_res: np.ndarray,
    perimeter_thickness: int = 3,
    veg_ignore_thr: float = 0.45,
    parallax_ratio_thr: float = 1.35,
    parallax_shift_px: int = 4,
) -> dict[str, np.ndarray]:
    """Layer 1 noise-robust target and weight maps computed from crisp modern RGB (train split only).

    1. Ghost / forest-buried GT roofs (>45% Excess-Green vegetation inside) -> valid_mask = 0 (ignored).
    2. Parallax-shifted roofs (shifted RGB contour has >1.35x stronger gradient) -> core supervised (1.0x),
       uncertain +-3px border ribbon downweighted (0.15x) and excluded from outer_perimeter supervision.
    3. Well-aligned roofs -> full 3.5x boundary weighting and outer_perimeter supervision.
    """
    H, W = lbl_res.shape
    fg = (lbl_res > 0).astype(np.uint8)
    valid_mask = np.ones((H, W), dtype=np.float32)
    perim_valid_mask = np.ones((H, W), dtype=np.float32)
    boundary_weight = np.ones((H, W), dtype=np.float32)
    clean_lbl = lbl_res.copy()

    # Crisp RGB vegetation & gradient cues
    R = img_rgb_clean[:, :, 0].astype(np.int16)
    G = img_rgb_clean[:, :, 1].astype(np.int16)
    B = img_rgb_clean[:, :, 2].astype(np.int16)
    is_veg = ((2 * G - R - B) > 25) & (G > 45)

    gray = cv2.cvtColor(img_rgb_clean, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)

    k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (perimeter_thickness, perimeter_thickness))
    k_band_good = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_band_shift = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    shifts = (
        (-parallax_shift_px, 0),
        (parallax_shift_px, 0),
        (0, -parallax_shift_px),
        (0, parallax_shift_px),
        (-parallax_shift_px, -parallax_shift_px),
        (parallax_shift_px, parallax_shift_px),
        (-parallax_shift_px, parallax_shift_px),
        (parallax_shift_px, -parallax_shift_px),
    )

    n_cc, cc_map, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    for c in range(1, n_cc):
        area = int(stats[c, cv2.CC_STAT_AREA])
        x = int(stats[c, cv2.CC_STAT_LEFT])
        y = int(stats[c, cv2.CC_STAT_TOP])
        w = int(stats[c, cv2.CC_STAT_WIDTH])
        h = int(stats[c, cv2.CC_STAT_HEIGHT])
        y0, y1 = max(0, y - 6), min(H, y + h + 6)
        x0, x1 = max(0, x - 6), min(W, x + w + 6)
        sub_cc = (cc_map[y0:y1, x0:x1] == c)

        # 1. Ghost / vegetation-buried roof check
        if area >= 24:
            veg_frac = float(is_veg[y0:y1, x0:x1][sub_cc].mean())
            if veg_frac > veg_ignore_thr:
                dil_ghost = cv2.dilate(sub_cc.astype(np.uint8), k_band_good) > 0
                valid_mask[y0:y1, x0:x1][dil_ghost] = 0.0
                perim_valid_mask[y0:y1, x0:x1][dil_ghost] = 0.0
                clean_lbl[y0:y1, x0:x1][sub_cc] = 0
                continue

        # 2. Outer ring alignment check
        sub_u8 = sub_cc.astype(np.uint8)
        ring = ((cv2.dilate(sub_u8, k_ring) > 0) ^ (cv2.erode(sub_u8, k_ring) > 0))
        ry, rx = np.where(ring)
        if len(ry) < 12:
            continue
        gy_idx = ry + y0
        gx_idx = rx + x0
        g0 = float(gmag[gy_idx, gx_idx].mean())
        best_g = g0
        for dy, dx in shifts:
            ny = gy_idx + dy
            nx = gx_idx + dx
            inb = (ny >= 0) & (ny < H) & (nx >= 0) & (nx < W)
            if inb.sum() >= 10:
                gv = float(gmag[ny[inb], nx[inb]].mean())
                if gv > best_g:
                    best_g = gv

        if area >= 48 and (best_g / (g0 + 1e-5)) > parallax_ratio_thr:
            # Parallax-shifted roof: downweight shifted border ribbon and exclude from outer_perimeter loss
            band = cv2.dilate(ring.astype(np.uint8), k_band_shift) > 0
            boundary_weight[y0:y1, x0:x1][band] = np.minimum(boundary_weight[y0:y1, x0:x1][band], 0.15)
            perim_valid_mask[y0:y1, x0:x1][band] = 0.0
        else:
            # Well-aligned roof: boost boundary loss weight to 3.5x
            band = cv2.dilate(ring.astype(np.uint8), k_band_good) > 0
            boundary_weight[y0:y1, x0:x1][band] = np.maximum(boundary_weight[y0:y1, x0:x1][band], 3.5)

    roof_mask = (clean_lbl > 0).astype(np.float32)
    outer_perim = compute_outer_perimeter(roof_mask, thickness=perimeter_thickness) * perim_valid_mask
    interior_dist = compute_interior_distance(roof_mask, max_dist_px=12.0)

    return {
        "clean_lbl": clean_lbl,
        "roof_mask": roof_mask,
        "outer_perimeter": outer_perim,
        "interior_dist": interior_dist,
        "boundary_weight": boundary_weight,
        "valid_mask": valid_mask,
        "perim_valid_mask": perim_valid_mask,
    }


def extract_instance_masks(
    raw_label: np.ndarray,
    instance_mode: InstanceMode = "merged",
    min_area_px: int = 16,
    max_instances: int = 64,
) -> list[np.ndarray]:
    """Extract binary instance masks at the current spatial resolution.

    - merged: connected components of (raw_label > 0).
    - separate_facets: connected components of (raw_label == 2), each expanded into adjacent
      contour pixels (raw_label == 1) so touching polygons stay separated without contour drop.
    """
    masks: list[np.ndarray] = []
    if instance_mode == "merged":
        fg = (raw_label > 0).astype(np.uint8)
        n_cc, cc_map, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        comps = []
        for c in range(1, n_cc):
            area = int(stats[c, cv2.CC_STAT_AREA])
            if area >= min_area_px:
                comps.append((area, c))
        comps.sort(reverse=True)
        for _, c in comps[:max_instances]:
            masks.append((cc_map == c).astype(np.float32))
        return masks

    interior = (raw_label == 2).astype(np.uint8)
    n_cc, cc_map, stats, _ = cv2.connectedComponentsWithStats(interior, connectivity=8)
    if n_cc <= 1:
        return masks
    cur = cc_map.astype(np.uint16)
    k = np.ones((3, 3), np.uint8)
    for _ in range(3):
        dil = cv2.dilate(cur, k)
        fill = (cur == 0) & (dil > 0) & (raw_label == 1)
        cur[fill] = dil[fill]
    comps = []
    for c in range(1, n_cc):
        area = int((cur == c).sum())
        if area >= min_area_px:
            comps.append((area, c))
    comps.sort(reverse=True)
    for _, c in comps[:max_instances]:
        masks.append((cur == c).astype(np.float32))
    return masks


def apply_1946_degradation(
    img_rgb: np.ndarray,
    rng: np.random.Generator,
    target_size: int,
    effective_scale_ratio: float = 1.0,
) -> np.ndarray:
    """Fast, physically calibrated 1946 Swiss aerial film degradation (returns uint8 HxWx3 grayscale-as-RGB)."""
    f = img_rgb.astype(np.float32) / 255.0

    jitter = rng.uniform(-0.20, 0.20, size=3).astype(np.float32)
    w = np.clip(FILM_GRAY_WEIGHTS * (1.0 + jitter), 0.01, None)
    w /= w.sum()
    gray = f[:, :, 0] * w[0] + f[:, :, 1] * w[1] + f[:, :, 2] * w[2]

    base_native_px = float(rng.uniform(66.0, 128.0))
    low_px = int(np.clip(round(base_native_px * effective_scale_ratio), 32, target_size))
    gray_lo = cv2.resize(gray, (low_px, low_px), interpolation=cv2.INTER_AREA)

    sigma = float(rng.uniform(0.15, 0.90))
    if sigma > 0.18:
        gray_lo = cv2.GaussianBlur(gray_lo, (0, 0), sigmaX=sigma)

    gamma = float(rng.uniform(0.65, 1.18))
    gain = float(rng.uniform(0.65, 1.18))
    offset = float(rng.uniform(0.0, 0.26))
    gray_lo = np.clip((np.clip(gray_lo, 0.0, 1.0) ** gamma) * gain + offset, 0.0, 1.0)

    noise_std = float(rng.uniform(0.008, 0.042))
    gray_lo = np.clip(gray_lo + rng.normal(0.0, noise_std, size=gray_lo.shape).astype(np.float32), 0.0, 1.0)

    if rng.random() < 0.60:
        q = int(rng.integers(45, 93))
        u8 = (gray_lo * 255.0).round().astype(np.uint8)
        ok, enc = cv2.imencode(".jpg", u8, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
            if dec is not None:
                gray_lo = dec.astype(np.float32) / 255.0

    r_interp = rng.random()
    if r_interp < 0.70:
        interp = cv2.INTER_LINEAR
    elif r_interp < 0.90:
        interp = cv2.INTER_CUBIC
    else:
        interp = cv2.INTER_NEAREST
    gray_up = cv2.resize(gray_lo, (target_size, target_size), interpolation=interp)
    gray_u8 = (np.clip(gray_up, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    return np.repeat(gray_u8[:, :, None], 3, axis=2)


class MultiScaleRoof1946Dataset(Dataset):
    """SWISSIMAGE 20,000 roof dataset with multi-scale context randomization, 1946 domain randomization,
    outer-perimeter + interior-distance supervision, and optional Layer-1 noise-robust weighting."""

    def __init__(
        self,
        manifest_path: str | Path,
        split: str = "train",
        img_size: int = 512,
        instance_mode: InstanceMode = "merged",
        degrade_mode: DegradeMode = "1946rand",
        clean_prob: float = 0.15,
        multiscale: bool = True,
        crop_scale_min: float = 0.45,
        crop_scale_max: float = 1.0,
        zoom_out_prob: float = 0.20,
        perimeter_thickness: int = 3,
        noise_robust: bool = True,
        label_dir_override: str | Path | None = None,
        max_samples: int | None = None,
        seed: int = 42,
    ):
        self.manifest_path = Path(manifest_path)
        self.data_root = self.manifest_path.parent
        self.split = split
        self.img_size = int(img_size)
        self.instance_mode: InstanceMode = instance_mode
        self.degrade_mode: DegradeMode = degrade_mode
        self.clean_prob = float(clean_prob) if degrade_mode == "mixed" else (1.0 if degrade_mode == "clean" else 0.0)
        self.multiscale = bool(multiscale) and (split == "train")
        self.crop_scale_min = float(crop_scale_min)
        self.crop_scale_max = float(crop_scale_max)
        self.zoom_out_prob = float(zoom_out_prob)
        self.perimeter_thickness = int(perimeter_thickness)
        self.noise_robust = bool(noise_robust) and (split == "train")
        self.label_dir_override = Path(label_dir_override) if (label_dir_override and split == "train") else None
        self.seed = int(seed)
        self.epoch = 0

        records = []
        with open(self.manifest_path) as f:
            for line in f:
                rec = json.loads(line)
                if rec["split"] == split:
                    records.append(rec)
        if max_samples is not None and max_samples < len(records):
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(records), size=max_samples, replace=False)
            records = [records[i] for i in sorted(idx)]
        self.records = records

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.records)

    def _random_multiscale_crop(
        self, img: np.ndarray, lbl: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, float]:
        H, W = lbl.shape[:2]
        mode_r = rng.random()

        if mode_r < self.zoom_out_prob:
            scale = float(rng.uniform(0.50, 0.85))
            nh, nw = max(64, int(round(H * scale))), max(64, int(round(W * scale)))
            im_s = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
            lb_s = cv2.resize(lbl, (nw, nh), interpolation=cv2.INTER_NEAREST)
            pad_top = int(rng.integers(0, H - nh + 1))
            pad_bot = H - nh - pad_top
            pad_left = int(rng.integers(0, W - nw + 1))
            pad_right = W - nw - pad_left
            im_p = cv2.copyMakeBorder(im_s, pad_top, pad_bot, pad_left, pad_right, cv2.BORDER_REFLECT_101)
            lb_p = cv2.copyMakeBorder(lb_s, pad_top, pad_bot, pad_left, pad_right, cv2.BORDER_REFLECT_101)
            return im_p, lb_p, 1.0 / scale

        if mode_r < self.zoom_out_prob + 0.25:
            return img, lbl, 1.0

        frac = float(rng.uniform(self.crop_scale_min, self.crop_scale_max))
        side = max(128, int(round(min(H, W) * frac)))
        max_y, max_x = H - side, W - side
        if rng.random() < 0.75:
            ys, xs = np.where((lbl[:, :, 0] if lbl.ndim == 3 else lbl) > 0)
            if len(ys) > 0:
                pick = int(rng.integers(0, len(ys)))
                cy, cx = int(ys[pick]), int(xs[pick])
                y0 = int(np.clip(cy - side // 2 + int(rng.integers(-side // 4, side // 4 + 1)), 0, max_y))
                x0 = int(np.clip(cx - side // 2 + int(rng.integers(-side // 4, side // 4 + 1)), 0, max_x))
            else:
                y0 = int(rng.integers(0, max_y + 1))
                x0 = int(rng.integers(0, max_x + 1))
        else:
            y0 = int(rng.integers(0, max_y + 1))
            x0 = int(rng.integers(0, max_x + 1))
        return img[y0 : y0 + side, x0 : x0 + side], lbl[y0 : y0 + side, x0 : x0 + side], frac

    def _load_label_and_ignore(self, rec: dict) -> tuple[np.ndarray, np.ndarray | None]:
        if self.label_dir_override is not None:
            cand = self.label_dir_override / f"{rec['basename']}.png"
            if cand.exists():
                lbl = np.array(Image.open(cand))
                ign_cand = self.label_dir_override.parent / "ignore_masks" / f"{rec['basename']}.png"
                ign = np.array(Image.open(ign_cand)) if ign_cand.exists() else None
                return lbl, ign
        return np.array(Image.open(self.data_root / rec["label_path"])), None

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        if self.split == "train":
            rng = np.random.default_rng((self.seed * 1000003 + self.epoch * 10007 + idx) & 0xFFFFFFFFFFFFFFFF)
        else:
            rng = np.random.default_rng(self.seed * 100003 + idx)

        img = np.array(Image.open(self.data_root / rec["image_path"]).convert("RGB"))
        lbl, ext_ign = self._load_label_and_ignore(rec)
        # Stack optional external ignore_mask onto label channel for identical crop/flip/rotate
        if ext_ign is not None:
            lbl_pair = np.stack([lbl, ext_ign], axis=-1)
        else:
            lbl_pair = lbl

        eff_scale = 1.0
        if self.multiscale:
            img, lbl_pair, eff_scale = self._random_multiscale_crop(img, lbl_pair, rng)

        if self.split == "train":
            if rng.random() < 0.5:
                img = np.ascontiguousarray(img[:, ::-1])
                lbl_pair = np.ascontiguousarray(lbl_pair[:, ::-1])
            if rng.random() < 0.5:
                img = np.ascontiguousarray(img[::-1, :])
                lbl_pair = np.ascontiguousarray(lbl_pair[::-1, :])
            k_rot = int(rng.integers(0, 4))
            if k_rot:
                img = np.ascontiguousarray(np.rot90(img, k_rot))
                lbl_pair = np.ascontiguousarray(np.rot90(lbl_pair, k_rot))

        interp_im = cv2.INTER_AREA if img.shape[0] > self.img_size else cv2.INTER_LINEAR
        img_res = cv2.resize(img, (self.img_size, self.img_size), interpolation=interp_im)
        if lbl_pair.ndim == 3:
            lbl_res = cv2.resize(lbl_pair[:, :, 0], (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
            ign_res = cv2.resize(lbl_pair[:, :, 1], (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
        else:
            lbl_res = cv2.resize(lbl_pair, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
            ign_res = None

        # Compute Layer 1 noise-robust maps on the CRISP RGB crop (before 1946 degradation!)
        if self.noise_robust:
            maps = build_layer1_noise_maps(img_res, lbl_res, perimeter_thickness=self.perimeter_thickness)
            clean_lbl = maps["clean_lbl"]
            roof_mask = maps["roof_mask"]
            outer_perim = maps["outer_perimeter"]
            interior_dist = maps["interior_dist"]
            boundary_weight = maps["boundary_weight"]
            valid_mask = maps["valid_mask"]
            perim_valid_mask = maps["perim_valid_mask"]
        else:
            clean_lbl = lbl_res
            roof_mask = (lbl_res > 0).astype(np.float32)
            outer_perim = compute_outer_perimeter(roof_mask, thickness=self.perimeter_thickness)
            interior_dist = compute_interior_distance(roof_mask, max_dist_px=12.0)
            k_bw = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            perim_band = (cv2.dilate((outer_perim > 0).astype(np.uint8), k_bw) > 0).astype(np.float32)
            boundary_weight = 1.0 + 2.5 * perim_band
            valid_mask = np.ones((self.img_size, self.img_size), dtype=np.float32)
            perim_valid_mask = np.ones((self.img_size, self.img_size), dtype=np.float32)

        if ign_res is not None:
            ext_valid = (ign_res == 0).astype(np.float32)
            valid_mask = valid_mask * ext_valid
            perim_valid_mask = perim_valid_mask * ext_valid
            outer_perim = outer_perim * ext_valid

        is_degraded = (rng.random() >= self.clean_prob)
        if is_degraded:
            img_in = apply_1946_degradation(img_res, rng, self.img_size, effective_scale_ratio=eff_scale)
        else:
            img_in = img_res
            if self.split == "train" and rng.random() < 0.5:
                alpha = float(rng.uniform(0.88, 1.12))
                beta = float(rng.uniform(-12.0, 12.0))
                img_in = np.clip(img_in.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        inst_masks = extract_instance_masks(clean_lbl, instance_mode=self.instance_mode, min_area_px=16, max_instances=64)
        mask_list = list(inst_masks)
        class_list = [0] * len(inst_masks)
        if outer_perim.sum() >= 16:
            mask_list.append(outer_perim)
            class_list.append(1)

        if len(mask_list) > 0:
            mask_labels = torch.from_numpy(np.stack(mask_list, axis=0)).float()
            class_labels = torch.tensor(class_list, dtype=torch.long)
        else:
            mask_labels = torch.zeros((0, self.img_size, self.img_size), dtype=torch.float32)
            class_labels = torch.zeros((0,), dtype=torch.long)

        raw_unit = (img_in.astype(np.float32) / 255.0).transpose(2, 0, 1)
        pixel_values = (raw_unit - IMAGENET_MEAN) / IMAGENET_STD

        return {
            "pixel_values": torch.from_numpy(pixel_values).float(),
            "raw_image": torch.from_numpy(raw_unit).float(),
            "mask_labels": mask_labels,
            "class_labels": class_labels,
            "roof_mask": torch.from_numpy(roof_mask[None]).float(),
            "outer_perimeter": torch.from_numpy(outer_perim[None]).float(),
            "interior_dist": torch.from_numpy(interior_dist[None]).float(),
            "boundary_weight": torch.from_numpy(boundary_weight[None]).float(),
            "valid_mask": torch.from_numpy(valid_mask[None]).float(),
            "perim_valid_mask": torch.from_numpy(perim_valid_mask[None]).float(),
            "basename": rec["basename"],
        }


def collate_m2f(batch: list[dict]) -> dict:
    return {
        "pixel_values": torch.stack([b["pixel_values"] for b in batch], dim=0),
        "raw_image": torch.stack([b["raw_image"] for b in batch], dim=0),
        "mask_labels": [b["mask_labels"] for b in batch],
        "class_labels": [b["class_labels"] for b in batch],
        "roof_mask": torch.stack([b["roof_mask"] for b in batch], dim=0),
        "outer_perimeter": torch.stack([b["outer_perimeter"] for b in batch], dim=0),
        "interior_dist": torch.stack([b["interior_dist"] for b in batch], dim=0),
        "boundary_weight": torch.stack([b["boundary_weight"] for b in batch], dim=0),
        "valid_mask": torch.stack([b["valid_mask"] for b in batch], dim=0),
        "perim_valid_mask": torch.stack([b["perim_valid_mask"] for b in batch], dim=0),
        "basename": [b["basename"] for b in batch],
    }
