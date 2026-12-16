#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=2
source /rcp-scratch/students/giovanni_matteo_emma/.santanto/setup/use_shared_environment.sh
cd /rcp-scratch/students/giovanni_matteo_emma/.santanto/swiss_46_roof_segmentation

OUT_DIR=/rcp-scratch/students/giovanni_matteo_emma/.santanto/cleaned_train_labels_v2_rigid_sam_ndsm
mkdir -p "$OUT_DIR"

echo "[ven 11 dic 2026, 09:43:16, CET] === START NON-DESTRUCTIVE DATASET CLEANING v2 (Rigid-SAM + Run1 + swisstopo nDSM) on GPU 2 ==="
python scripts/clean_train_dataset_v2.py \
    --output-dir "$OUT_DIR" \
    --use-ndsm \
    --io-workers 12 \
    --preview-count 20
echo "[ven 11 dic 2026, 09:43:16, CET] === DATASET CLEANING v2 COMPLETE ==="
