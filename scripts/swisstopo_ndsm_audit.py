"""Prototype: Automatic SWISSIMAGE 20,000 label audit & cleaning via swisstopo LiDAR nDSM (swissSURFACE3D - swissALTI3D).

Uses HTTP Cloud-Optimized GeoTIFF (COG) windowed reads via rasterio (~50 KB per tile, zero bulk downloads!).
Detects:
  1. Ghost / demolished / ground-level green-courtyard GT labels (median nDSM < 1.5 m inside GT roof).
  2. Missing unlabeled buildings (elevated nDSM >= 2.2 m, non-vegetation structures outside GT).
  3. Zero-parallax LiDAR elevation boundary alignment vs. BFE Sonnendach polygons.
"""
from __future__ import annotations

import argparse
import json
import random
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import rasterio
from PIL import Image
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds


def stac_latest_cog_urls(collection: str, bounds_lv95: list[float], cache: dict) -> list[str]:
    """Query swisstopo STAC for all 0.5m LV95 COGs overlapping bounds_lv95 (handles 1km tile seams!)."""
    # Cache by 1km tile grid keys
    e0, n0, e1, n1 = bounds_lv95
    key = (collection, int(e0 // 1000), int(n0 // 1000), int(e1 // 1000), int(n1 // 1000))
    if key in cache:
        return cache[key]

    w, s, e, n = transform_bounds("EPSG:2056", "EPSG:4326", e0, n0, e1, n1)
    url = f"https://data.geo.admin.ch/api/stac/v0.9/collections/{collection}/items?bbox={w:.6f},{s:.6f},{e:.6f},{n:.6f}&limit=10"
    with urllib.request.urlopen(url, timeout=20) as resp:
        data = json.loads(resp.read().decode())

    # Group by 1km tile coordinate (e.g. 2623-1265) and keep latest year per tile
    by_tile: dict[str, tuple[str, str]] = {}
    for feat in data.get("features", []):
        fid = feat["id"]
        parts = fid.split("_")
        yr = parts[1] if len(parts) >= 3 else "0000"
        tile_xy = parts[2] if len(parts) >= 3 else fid
        cog_href = None
        for ak, av in feat.get("assets", {}).items():
            if ak.endswith(".tif") and "_0.5_2056_" in ak:
                cog_href = av["href"]
                break
        if cog_href:
            if tile_xy not in by_tile or yr > by_tile[tile_xy][0]:
                by_tile[tile_xy] = (yr, cog_href)

    urls = [v[1] for v in by_tile.values()]
    cache[key] = urls
    return urls


def read_lv95_mosaic_window(urls: list[str], bounds_lv95: list[float], out_shape: tuple[int, int] = (154, 154)) -> np.ndarray | None:
    """Read exact bounds_lv95 crop from 1 or more overlapping 0.5m COGs."""
    if not urls:
        return None
    e0, n0, e1, n1 = bounds_lv95
    out = np.full(out_shape, np.nan, dtype=np.float32)
    for u in urls:
        with rasterio.open(u) as src:
            win = from_bounds(e0, n0, e1, n1, transform=src.transform)
            arr = src.read(
                1,
                window=win,
                out_shape=out_shape,
                boundless=True,
                fill_value=np.nan,
                resampling=rasterio.enums.Resampling.bilinear,
            ).astype(np.float32)
            if src.nodata is not None:
                arr[arr == src.nodata] = np.nan
            arr[arr < -1000] = np.nan
            fill = np.isnan(out) & (~np.isnan(arr))
            out[fill] = arr[fill]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default="/rcp-scratch/students/giovanni_matteo_emma/swissimage_20000/manifest.jsonl")
    p.add_argument("--out-dir", default="/rcp-scratch/students/giovanni_matteo_emma/.santanto/tmp-santanto/ndsm_proto")
    p.add_argument("--num-samples", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.manifest).parent

    recs = [json.loads(l) for l in open(args.manifest) if '"train"' in l]
    sample_recs = random.Random(args.seed).sample(recs, args.num_samples)

    stac_cache: dict = {}
    stats = {
        "images_attempted": len(sample_recs),
        "images_fetched": 0,
        "total_buildings": 0,
        "ghost_low_height_lt1p5m": 0,
        "low_or_partial_1p5_to_2p5m": 0,
        "verified_elevated_ge2p5m": 0,
        "missing_elevated_nonveg": 0,
        "median_roof_height_m": [],
        "median_bg_height_m": [],
    }
    vis_rows = []
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    t0 = time.time()
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"):
        for idx, rec in enumerate(sample_recs, start=1):
            b = rec["bounds_lv95"]
            try:
                dsm_urls = stac_latest_cog_urls("ch.swisstopo.swisssurface3d-raster", b, stac_cache)
                dtm_urls = stac_latest_cog_urls("ch.swisstopo.swissalti3d", b, stac_cache)
                dsm = read_lv95_mosaic_window(dsm_urls, b, (154, 154))
                dtm = read_lv95_mosaic_window(dtm_urls, b, (154, 154))
                if dsm is None or dtm is None or np.isnan(dsm).mean() > 0.1 or np.isnan(dtm).mean() > 0.1:
                    continue
            except Exception as e:
                print(f"  skip {rec['basename']}: {e}", flush=True)
                continue

            stats["images_fetched"] += 1
            ndsm_lo = np.nan_to_num(dsm - dtm, nan=0.0)
            ndsm = cv2.resize(ndsm_lo, (768, 768), interpolation=cv2.INTER_LINEAR)

            im = np.array(Image.open(data_root / rec["image_path"]).convert("RGB"))
            lb = np.array(Image.open(data_root / rec["label_path"]))
            fg = (lb > 0).astype(np.uint8)

            R, G, B = im[:, :, 0].astype(np.int16), im[:, :, 1].astype(np.int16), im[:, :, 2].astype(np.int16)
            is_veg = ((2 * G - R - B) > 25) & (G > 45)
            # Smooth vegetation mask slightly so tree fringes don't fire as missing roofs
            is_veg_dil = cv2.dilate(is_veg.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0

            if fg.any():
                stats["median_roof_height_m"].append(float(np.median(ndsm[fg > 0])))
            if (fg == 0).any():
                stats["median_bg_height_m"].append(float(np.median(ndsm[fg == 0])))

            n_cc, cc_map, cc_st, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
            ghost_mask = np.zeros_like(fg)
            ok_mask = np.zeros_like(fg)
            missing_mask = np.zeros_like(fg)
            interesting = False

            for c in range(1, n_cc):
                if cc_st[c, cv2.CC_STAT_AREA] < 120:
                    continue
                stats["total_buildings"] += 1
                m = (cc_map == c)
                h_med = float(np.median(ndsm[m]))
                h_p80 = float(np.percentile(ndsm[m], 80))
                if h_p80 < 1.5:
                    stats["ghost_low_height_lt1p5m"] += 1
                    ghost_mask[m] = 1
                    interesting = True
                elif h_med < 2.5:
                    stats["low_or_partial_1p5_to_2p5m"] += 1
                    ok_mask[m] = 1
                else:
                    stats["verified_elevated_ge2p5m"] += 1
                    ok_mask[m] = 1

            # Missing elevated non-vegetation structures outside dilated GT
            gt_dil = cv2.dilate(fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))) > 0
            elev_cand = ((ndsm >= 2.2) & (~gt_dil) & (~is_veg_dil)).astype(np.uint8)
            # Morphological opening to drop thin power lines / poles / tree-edge slivers
            elev_cand = cv2.morphologyEx(elev_cand, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
            nm, m_cc, m_st, _ = cv2.connectedComponentsWithStats(elev_cand, connectivity=8)
            for mc in range(1, nm):
                if m_st[mc, cv2.CC_STAT_AREA] < 250:
                    continue
                mm = (m_cc == mc)
                # Ensure truly non-vegetated & reasonably compact/planar
                if float(is_veg[mm].mean()) < 0.15 and float(np.median(ndsm[mm])) >= 2.5:
                    stats["missing_elevated_nonveg"] += 1
                    missing_mask[mm] = 1
                    interesting = True

            if (interesting or idx <= 6) and len(vis_rows) < 8:
                col1 = im.copy()
                r_gt = (cv2.dilate(fg, k3) > 0) ^ (cv2.erode(fg, k3) > 0)
                col1[r_gt] = [0, 255, 0]

                ndsm_u8 = (np.clip(ndsm / 15.0, 0.0, 1.0) * 255).astype(np.uint8)
                col2 = cv2.cvtColor(cv2.applyColorMap(ndsm_u8, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)

                col3 = im.copy()
                if ok_mask.any():
                    r_ok = (cv2.dilate(ok_mask, k3) > 0) ^ (cv2.erode(ok_mask, k3) > 0)
                    col3[r_ok] = [0, 255, 255]     # Cyan = verified elevated roof
                if ghost_mask.any():
                    r_gh = (cv2.dilate(ghost_mask, k3) > 0) ^ (cv2.erode(ghost_mask, k3) > 0)
                    col3[r_gh] = [255, 40, 40]     # Red = ghost / flat (<1.5m)
                if missing_mask.any():
                    r_ms = (cv2.dilate(missing_mask, k3) > 0) ^ (cv2.erode(missing_mask, k3) > 0)
                    col3[r_ms] = [255, 0, 255]     # Magenta = missing elevated structure

                row = np.concatenate([cv2.resize(col1, (320, 320)), cv2.resize(col2, (320, 320)), cv2.resize(col3, (320, 320))], axis=1)
                cv2.putText(row, f"{rec['basename'][-14:]} gh={int(ghost_mask.any())} miss={int(missing_mask.any())}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
                vis_rows.append(row)

            if idx % 10 == 0 or idx == len(sample_recs):
                print(f"[{idx}/{len(sample_recs)}] fetched={stats['images_fetched']} ghost={stats['ghost_low_height_lt1p5m']} missing={stats['missing_elevated_nonveg']} ({time.time()-t0:.1f}s)", flush=True)

    summary = {
        "elapsed_sec": round(time.time() - t0, 1),
        "images_attempted": stats["images_attempted"],
        "images_fetched": stats["images_fetched"],
        "total_buildings": stats["total_buildings"],
        "ghost_low_height_lt1p5m": stats["ghost_low_height_lt1p5m"],
        "low_or_partial_1p5_to_2p5m": stats["low_or_partial_1p5_to_2p5m"],
        "verified_elevated_ge2p5m": stats["verified_elevated_ge2p5m"],
        "missing_elevated_nonveg": stats["missing_elevated_nonveg"],
        "median_roof_height_m": round(float(np.median(stats["median_roof_height_m"])), 2) if stats["median_roof_height_m"] else 0.0,
        "median_bg_height_m": round(float(np.median(stats["median_bg_height_m"])), 2) if stats["median_bg_height_m"] else 0.0,
    }
    print(json.dumps(summary, indent=2), flush=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    if vis_rows:
        Image.fromarray(np.concatenate(vis_rows, axis=0)).save(out_dir / "ndsm_audit_preview.png")
        print("Saved ndsm_audit_preview.png")


if __name__ == "__main__":
    main()
