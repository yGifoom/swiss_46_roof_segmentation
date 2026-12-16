"""Print side-by-side comparison of Run 1 (Layer 1), Run 2 (Raw SAM), and Run 3 (Clean v2 Rigid-SAM+nDSM 2-GPU DDP)."""
import json
from pathlib import Path

BASE = Path("/rcp-scratch/students/giovanni_matteo_emma/.santanto/runs")
runs = [
    ("Run 1: Layer 1 (14 ep)", BASE / "m2f_ms_perim_layer1"),
    ("Run 2: Layer 1 + Raw SAM (16 ep)", BASE / "m2f_ms_perim_layer1_sam"),
    ("Run 3: Clean v2 Rigid+nDSM (20 ep)", BASE / "m2f_ms_perim_v3_clean_ddp"),
]

for eval_name in ["eval_test_1946rand.json", "eval_test_clean.json"]:
    print(f"\n=== {eval_name} ===")
    print(f"{'Run':36s} | {'Mode':10s} | {'IoU':6s} | {'Dice':6s} | {'B-IoU':6s} | {'Tol2':6s} | {'PerimF1':7s} | {'InstF1':6s}")
    print("-" * 102)
    for label, rdir in runs:
        p = rdir / eval_name
        if not p.exists():
            print(f"{label:36s} | (pending)")
            continue
        d = json.loads(p.read_text())
        for mode_k, mode_lbl in [("single_scale", "1.0x"), ("multiscale_overlapping", "1.0+1.5x")]:
            m = d[mode_k]
            print(
                f"{label:36s} | {mode_lbl:10s} | {m['pixel_iou']:.4f} | {m['pixel_dice']:.4f} | "
                f"{m['boundary_iou']:.4f} | {m['tol2px_iou']:.4f} | {m['perimeter_f1']:.4f}  | {m['inst_f1']:.4f}"
            )
