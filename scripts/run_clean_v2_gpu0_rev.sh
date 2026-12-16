#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=0
source /rcp-scratch/students/giovanni_matteo_emma/.santanto/setup/use_shared_environment.sh
cd /rcp-scratch/students/giovanni_matteo_emma/.santanto/swiss_46_roof_segmentation

OUT_DIR=/rcp-scratch/students/giovanni_matteo_emma/.santanto/cleaned_train_labels_v2_rigid_sam_ndsm
echo "[ven 11 dic 2026, 10:18:37, CET] === START REVERSE CLEANER HELPER (GPU 0) -> $OUT_DIR ==="
python scripts/clean_train_dataset_v2.py \
    --output-dir "$OUT_DIR" \
    --use-ndsm \
    --io-workers 12 \
    --preview-count 0 \
    --reverse
echo "[ven 11 dic 2026, 10:18:37, CET] === REVERSE CLEANER HELPER COMPLETE ==="
