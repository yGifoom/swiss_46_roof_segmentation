import numpy as np
from roof_segmentation.mask2former_pipeline.dataset import (
    compute_interior_distance,
    compute_outer_perimeter,
    extract_instance_masks,
)
from roof_segmentation.mask2former_pipeline.inference import RoofMetricsAccumulator, feather_window, tile_positions


def test_outer_perimeter_ignores_internal_ridges():
    # Single 40x40 building with an internal Sonnendach ridge (label == 1) splitting it in half
    lbl = np.zeros((80, 80), dtype=np.uint8)
    lbl[20:60, 20:60] = 2
    lbl[20:60, 39:41] = 1  # internal ridge
    # Merged building mask
    roof = (lbl > 0).astype(np.float32)
    perim = compute_outer_perimeter(roof, thickness=3)
    # Center interior ridge must NOT be marked as outer perimeter
    assert perim[35:45, 39:41].sum() == 0.0
    # Outer edge must be marked
    assert perim[20, 30] == 1.0
    assert perim[59, 30] == 1.0


def test_merged_vs_separate_facets():
    lbl = np.zeros((80, 80), dtype=np.uint8)
    lbl[10:50, 10:50] = 2
    lbl[10:50, 29:31] = 1  # internal ridge
    merged = extract_instance_masks(lbl, instance_mode="merged", min_area_px=16)
    separate = extract_instance_masks(lbl, instance_mode="separate_facets", min_area_px=16)
    assert len(merged) == 1
    assert len(separate) == 2
    assert merged[0].sum() == 40 * 40


def test_interior_distance_and_feather_window():
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[16:48, 16:48] = 1
    dt = compute_interior_distance(mask, max_dist_px=12.0)
    assert dt[0, 0] == 0.0
    assert dt[32, 32] == 1.0
    win = feather_window(64, 64)
    assert win.min() > 0.0
    assert win[32, 32] > win[0, 0]
    assert tile_positions(768, 512, 256) == [0, 256]


def test_metrics_accumulator_exact_and_shifted():
    gt = np.zeros((64, 64), dtype=np.uint8)
    gt[16:48, 16:48] = 1
    pred_exact = gt.copy()
    acc = RoofMetricsAccumulator(min_inst_area=16)
    acc.update(pred_exact, gt, compute_outer_perimeter(pred_exact) > 0)
    m = acc.compute()
    assert m["pixel_iou"] == 1.0
    assert m["inst_f1"] == 1.0
    assert m["perimeter_f1"] == 1.0


def test_layer1_ghost_and_parallax_maps():
    from roof_segmentation.mask2former_pipeline.dataset import build_layer1_noise_maps

    # 1. Ghost green-pasture roof should be masked out (valid_mask == 0, clean_lbl == 0)
    img = np.full((128, 128, 3), (40, 150, 40), dtype=np.uint8)  # bright green vegetation
    lbl = np.zeros((128, 128), dtype=np.uint8)
    lbl[20:50, 20:50] = 2
    # 2. Well-aligned gray roof on dark asphalt background
    img[70:110, 70:110] = (180, 160, 150)  # roof
    img[60:120, 60:70] = (50, 50, 50)
    img[60:120, 110:120] = (50, 50, 50)
    img[60:70, 60:120] = (50, 50, 50)
    img[110:120, 60:120] = (50, 50, 50)
    lbl[70:110, 70:110] = 2

    maps = build_layer1_noise_maps(img, lbl)
    assert maps["valid_mask"][35, 35] == 0.0
    assert maps["clean_lbl"][35, 35] == 0
    assert maps["valid_mask"][90, 90] == 1.0
    assert maps["boundary_weight"][70, 90] == 3.5
    assert maps["outer_perimeter"][70, 90] == 1.0
