import argparse
import json
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from roof_segmentation.mask2former_pipeline import Mask2FormerRoofModel, predict_multiscale
from roof_segmentation.viewer.service import WMSProvider

# Swiss EPSG:2056 WMTS matrix 25 grid (1.0 m/px, 256x256 tiles)
_WMTS25_ORIGIN_X = 2420000.0
_WMTS25_ORIGIN_Y = 1350000.0
_WMTS25_TILE_M = 256.0


def _tile_bounds_lv95(col: int, row: int, jgw_path: Path | None = None, size_px: int = 256):
    if jgw_path is not None and jgw_path.is_file():
        vals = [float(x) for x in jgw_path.read_text().split()[:6]]
        px, _, _, py, x0, y0 = vals
        min_x = x0 - px / 2.0
        max_y = y0 - py / 2.0
        return (min_x, max_y + size_px * py, min_x + size_px * px, max_y)
    left = _WMTS25_ORIGIN_X + col * _WMTS25_TILE_M
    top = _WMTS25_ORIGIN_Y - row * _WMTS25_TILE_M
    return (left, top - _WMTS25_TILE_M, left + _WMTS25_TILE_M, top)


def _load_or_fetch_rgb(path: Path, provider: WMSProvider, source: str, bounds, size_hw: tuple[int, int]) -> np.ndarray:
    if path.is_file():
        return np.array(Image.open(path).convert("RGB"))
    patch = provider.fetch(source, bounds, size_hw)
    arr = (patch.image.permute(1, 2, 0).clamp(0, 1).numpy() * 255.0).round().astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path, quality=95)
    return arr


def rigid_align_1946_to_2026(p46: np.ndarray, p26: np.ndarray, max_shift: int = 40):
    a = cv2.resize(p46, (p46.shape[1] // 4, p46.shape[0] // 4), interpolation=cv2.INTER_AREA)
    b = cv2.resize(p26, (p26.shape[1] // 4, p26.shape[0] // 4), interpolation=cv2.INTER_AREA)
    ms = max(1, max_shift // 4)
    best_score, best_dy, best_dx = -1.0, 0, 0
    H, W = a.shape
    for dy in range(-ms, ms + 1):
        for dx in range(-ms, ms + 1):
            y0a, y1a = max(0, -dy), min(H, H - dy)
            x0a, x1a = max(0, -dx), min(W, W - dx)
            y0b, y1b = max(0, dy), min(H, H + dy)
            x0b, x1b = max(0, dx), min(W, W + dx)
            score = float((a[y0a:y1a, x0a:x1a] * b[y0b:y1b, x0b:x1b]).sum())
            if score > best_score:
                best_score, best_dy, best_dx = score, dy * 4, dx * 4
    H1, W1 = p46.shape
    f_score, f_dy, f_dx = -1.0, best_dy, best_dx
    for dy in range(best_dy - 4, best_dy + 5):
        for dx in range(best_dx - 4, best_dx + 5):
            y0a, y1a = max(0, -dy), min(H1, H1 - dy)
            x0a, x1a = max(0, -dx), min(W1, W1 - dx)
            y0b, y1b = max(0, dy), min(H1, H1 + dy)
            x0b, x1b = max(0, dx), min(W1, W1 + dx)
            score = float((p46[y0a:y1a, x0a:x1a] * p26[y0b:y1b, x0b:x1b]).sum())
            if score > f_score:
                f_score, f_dy, f_dx = score, dy, dx
    return f_dy, f_dx


def shift_arr(arr: np.ndarray, dy: int, dx: int):
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(arr, M, (arr.shape[1], arr.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def classify_change(mask46: np.ndarray, mask26: np.ndarray, min_area: int = 45, tol_px: int = 4):
    """Classify buildings into Kept, Demolished, Newly Built."""
    k_tol = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol_px + 1, 2 * tol_px + 1))
    m46_dil = cv2.dilate(mask46.astype(np.uint8), k_tol) > 0
    m26_dil = cv2.dilate(mask26.astype(np.uint8), k_tol) > 0

    n46, cc46, st46, _ = cv2.connectedComponentsWithStats(mask46.astype(np.uint8), connectivity=8)
    n26, cc26, st26, _ = cv2.connectedComponentsWithStats(mask26.astype(np.uint8), connectivity=8)

    kept_mask = np.zeros_like(mask46, dtype=np.uint8)
    demo_mask = np.zeros_like(mask46, dtype=np.uint8)
    new_mask = np.zeros_like(mask46, dtype=np.uint8)

    n_kept = 0
    n_demo = 0
    n_new = 0

    for c in range(1, n46):
        area = int(st46[c, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        comp = (cc46 == c)
        ov = float((comp & m26_dil).sum()) / float(area)
        if ov >= 0.25:
            n_kept += 1
            # Mark actual 2026 overlapping footprint as kept when matched
        else:
            n_demo += 1
            demo_mask[comp] = 1

    for c in range(1, n26):
        area = int(st26[c, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        comp = (cc26 == c)
        ov = float((comp & m46_dil).sum()) / float(area)
        if ov >= 0.25:
            kept_mask[comp] = 1
        else:
            n_new += 1
            new_mask[comp] = 1

    # Ensure no overlap in visualization priority: kept > demolished > new
    demo_mask[kept_mask > 0] = 0
    new_mask[(kept_mask > 0) | (demo_mask > 0)] = 0

    return {
        "n46": n_kept + n_demo,
        "n_kept": n_kept,
        "n_demo": n_demo,
        "n_new": n_new,
        "n26": n_kept + n_new,
        "area_kept": int(kept_mask.sum()),
        "area_demo": int(demo_mask.sum()),
        "area_new": int(new_mask.sum()),
        "kept_mask": kept_mask,
        "demo_mask": demo_mask,
        "new_mask": new_mask,
    }


def render_overlay(bg_rgb: np.ndarray, kept: np.ndarray, demo: np.ndarray, new: np.ndarray, alpha: float = 0.52):
    # Slightly desaturate background so change colors pop cleanly
    gray = cv2.cvtColor(bg_rgb, cv2.COLOR_RGB2GRAY)
    bg_desat = (0.45 * bg_rgb.astype(np.float32) + 0.55 * np.stack([gray]*3, axis=-1).astype(np.float32))
    out = bg_desat.copy()

    # Slide-palette colors (RGB):
    # Kept = Deep Teal #2A9D8F (42, 157, 143)
    # Demolished = Coral/Terracotta #E05A3F (224, 90, 63)
    # Newly Built = Warm Amber Gold #F2B705 (242, 183, 5)
    colors = [
        (kept > 0, np.array([42, 168, 152], dtype=np.float32), (30, 210, 190)),
        (new > 0, np.array([242, 183, 5], dtype=np.float32), (255, 210, 50)),
        (demo > 0, np.array([224, 82, 62], dtype=np.float32), (255, 105, 85)),
    ]
    for m, fill, edge in colors:
        if m.any():
            out[m] = (1.0 - alpha) * out[m] + alpha * fill
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, cnts, -1, edge, 2)
    return np.clip(out, 0, 255).astype(np.uint8)


def parse_args():
    p = argparse.ArgumentParser(description="Compute 1946 vs. 2026 roof change maps using a trained Run 3 checkpoint.")
    p.add_argument("--checkpoint", type=Path, required=True, help="Path to Mask2FormerRoofModel checkpoint (best.pt)")
    p.add_argument("--output-dir", type=Path, default=Path("runs/change_analysis_1946_2026"))
    p.add_argument("--img26-dir", type=Path, default=Path("data/change_map_2026"))
    p.add_argument("--lausanne-1946-dir", type=Path, default=Path("data/lausanne_1946_sample/tiles/25"))
    p.add_argument("--ecublens-1946-dir", type=Path, default=Path("data/ecublens_1946_sample/tiles/25"))
    p.add_argument("--cal-dir", type=Path, default=Path("cache_1946_calibration"))
    p.add_argument("--data-root", type=Path, default=Path("data/swissimage_20000"))
    p.add_argument("--offline", action="store_true", help="Disable automatic swisstopo WMS fallback for missing tiles")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    provider = WMSProvider(enabled=not args.offline)
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = Mask2FormerRoofModel(pretrained_name=ck["args"]["pretrained"]).to(device)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()

    img26_dir = args.img26_dir
    site_configs = [
        ("lausanne", args.lausanne_1946_dir,
         [(c, r) for c in range(460, 465) for r in (769, 770)]),
        ("ecublens", args.ecublens_1946_dir,
         [(439, 767), (440, 767), (441, 767), (439, 768)]),
    ]

    summary = {"sites": {}, "per_tile": []}

    for site, dir46, coords in site_configs:
        s_kept = s_demo = s_new = 0
        a_kept = a_demo = a_new = 0
        tile_data = {}

        for col, row in coords:
            p46_path = dir46 / str(col) / f"{row}.jpeg"
            p26_path = img26_dir / f"{site}_25_{col}_{row}_2026.jpg"
            bounds = _tile_bounds_lv95(col, row, p46_path.with_suffix(".jgw"))
            im46 = _load_or_fetch_rgb(p46_path, provider, "1946", bounds, (256, 256))
            im26 = _load_or_fetch_rgb(p26_path, provider, "2026", bounds, (768, 768))

            # Scale-matched inference for 1946 (1.0 m/px -> 0.30-0.50 m/px) & 2026 (0.33 m/px)
            o46 = predict_multiscale(
                model, im46, scales=(2.0, 3.333), scale_weights=(0.40, 0.60),
                base_hw=(768, 768), patch_size=512, overlap=0.5, tta=False, device=device,
            )
            o26 = predict_multiscale(
                model, im26, scales=(1.0, 1.5), scale_weights=(0.45, 0.55),
                base_hw=(768, 768), patch_size=512, overlap=0.5, tta=False, device=device,
            )

            p46 = o46["roof_prob"]
            p26 = o26["roof_prob"]

            dy, dx = rigid_align_1946_to_2026(p46, p26, max_shift=40)
            p46_al = shift_arr(p46, dy, dx)
            im46_up = shift_arr(cv2.resize(im46, (768, 768), interpolation=cv2.INTER_CUBIC), dy, dx)

            m46 = p46_al >= 0.48
            m26 = p26 >= 0.50
            res = classify_change(m46, m26, min_area=45, tol_px=4)

            s_kept += res["n_kept"]
            s_demo += res["n_demo"]
            s_new += res["n_new"]
            a_kept += res["area_kept"]
            a_demo += res["area_demo"]
            a_new += res["area_new"]

            ov_26 = render_overlay(im26, res["kept_mask"], res["demo_mask"], res["new_mask"], alpha=0.56)
            Image.fromarray(ov_26).save(out_dir / f"{site}_{col}_{row}_change.png")
            tile_data[(col, row)] = (im46_up, im26, ov_26, res)

            rec = {
                "site": site, "tile": f"25_{col}_{row}", "shift_px": [dy, dx],
                "n46": res["n46"], "n_kept": res["n_kept"], "n_demo": res["n_demo"], "n_new": res["n_new"],
                "area_kept": res["area_kept"], "area_demo": res["area_demo"], "area_new": res["area_new"],
            }
            summary["per_tile"].append(rec)
            print(f"{site} 25_{col}_{row} | shift=({dy},{dx}) | 1946={res['n46']} kept={res['n_kept']} demo={res['n_demo']} new={res['n_new']}", flush=True)

        n46_tot = max(1, s_kept + s_demo)
        a46_tot = max(1, a_kept + a_demo)
        summary["sites"][site] = {
            "n_1946": s_kept + s_demo, "n_kept": s_kept, "n_demo": s_demo, "n_new": s_new, "n_2026": s_kept + s_new,
            "kept_pct_bldg": round(100.0 * s_kept / n46_tot, 1),
            "demo_pct_bldg": round(100.0 * s_demo / n46_tot, 1),
            "new_vs_1946_pct_bldg": round(100.0 * s_new / n46_tot, 1),
            "new_share_2026_pct_bldg": round(100.0 * s_new / max(1, s_kept + s_new), 1),
            "kept_pct_area": round(100.0 * a_kept / a46_tot, 1),
            "demo_pct_area": round(100.0 * a_demo / a46_tot, 1),
            "new_vs_1946_pct_area": round(100.0 * a_new / a46_tot, 1),
            "new_share_2026_pct_area": round(100.0 * a_new / max(1, a_kept + a_new), 1),
        }

        # Stitch Lausanne 5x2 mosaic & Ecublens 3x1 top strip
        if site == "lausanne":
            for kind, idx_k in [("1946", 0), ("2026", 1), ("change", 2)]:
                rows_img = []
                for r in (769, 770):
                    rows_img.append(np.concatenate([tile_data[(c, r)][idx_k] for c in range(460, 465)], axis=1))
                mosaic = np.concatenate(rows_img, axis=0)
                Image.fromarray(mosaic).resize((mosaic.shape[1] // 2, mosaic.shape[0] // 2), Image.LANCZOS).save(out_dir / f"lausanne_mosaic_{kind}.png")
        elif site == "ecublens":
            for kind, idx_k in [("1946", 0), ("2026", 1), ("change", 2)]:
                strip = np.concatenate([tile_data[(c, 767)][idx_k] for c in (439, 440, 441)], axis=1)
                Image.fromarray(strip).resize((strip.shape[1] // 2, strip.shape[0] // 2), Image.LANCZOS).save(out_dir / f"ecublens_strip_{kind}.png")

    # Combined Lausanne + Ecublens (14 tiles, 0.92 km^2)
    tk = sum(summary["sites"][s]["n_kept"] for s in ("lausanne", "ecublens"))
    td = sum(summary["sites"][s]["n_demo"] for s in ("lausanne", "ecublens"))
    tn = sum(summary["sites"][s]["n_new"] for s in ("lausanne", "ecublens"))
    summary["combined_lausanne_ecublens"] = {
        "n_1946": tk + td, "n_kept": tk, "n_demo": td, "n_new": tn, "n_2026": tk + tn,
        "kept_pct_bldg": round(100.0 * tk / max(1, tk + td), 1),
        "demo_pct_bldg": round(100.0 * td / max(1, tk + td), 1),
        "new_vs_1946_pct_bldg": round(100.0 * tn / max(1, tk + td), 1),
        "new_share_2026_pct_bldg": round(100.0 * tn / max(1, tk + tn), 1),
    }

    # Dataset 2: Nationwide 60 aligned 1946/2026 pairs (cache_1946_calibration)
    cal_dir = args.cal_dir
    data_root = args.data_root
    if cal_dir.is_dir() and (data_root / "manifest.jsonl").is_file():
        manifest_map = {}
        for line in open(data_root / "manifest.jsonl"):
            r = json.loads(line)
            manifest_map[r["basename"]] = r

        nk = nd = nn = ak = ad = an = 0
        matched_60 = 0
        for p46_file in sorted(cal_dir.glob("*_256.png")):
            bn = p46_file.name.replace("_256.png", "")
            if bn not in manifest_map:
                continue
            rec = manifest_map[bn]
            im46 = np.array(Image.open(p46_file).convert("RGB"))
            im26 = np.array(Image.open(data_root / rec["image_path"]).convert("RGB"))
            o46 = predict_multiscale(
                model, im46, scales=(1.0, 1.5), scale_weights=(0.45, 0.55),
                base_hw=(512, 512), patch_size=512, overlap=0.5, tta=False, device=device,
            )
            o26 = predict_multiscale(
                model, im26, scales=(1.0, 1.5), scale_weights=(0.45, 0.55),
                base_hw=(512, 512), patch_size=512, overlap=0.5, tta=False, device=device,
            )
            dy, dx = rigid_align_1946_to_2026(o46["roof_prob"], o26["roof_prob"], max_shift=48)
            p46_al = shift_arr(o46["roof_prob"], dy, dx)
            res = classify_change(p46_al >= 0.48, o26["roof_prob"] >= 0.50, min_area=100, tol_px=8)
            nk += res["n_kept"]
            nd += res["n_demo"]
            nn += res["n_new"]
            ak += res["area_kept"]
            ad += res["area_demo"]
            an += res["area_new"]
            matched_60 += 1

        summary["nationwide_60_pairs"] = {
            "tiles": matched_60,
            "n_1946": nk + nd, "n_kept": nk, "n_demo": nd, "n_new": nn, "n_2026": nk + nn,
            "kept_pct_bldg": round(100.0 * nk / max(1, nk + nd), 1),
            "demo_pct_bldg": round(100.0 * nd / max(1, nk + nd), 1),
            "new_vs_1946_pct_bldg": round(100.0 * nn / max(1, nk + nd), 1),
            "new_share_2026_pct_bldg": round(100.0 * nn / max(1, nk + nn), 1),
            "kept_pct_area": round(100.0 * ak / max(1, ak + ad), 1),
            "demo_pct_area": round(100.0 * ad / max(1, ak + ad), 1),
            "new_vs_1946_pct_area": round(100.0 * an / max(1, ak + ad), 1),
        }
    else:
        print(f"Skipping nationwide 60-pair summary (missing {cal_dir} or {data_root / 'manifest.jsonl'}).", flush=True)

    (out_dir / "change_summary.json").write_text(json.dumps(summary, indent=2))
    print("=== SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_tile"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
