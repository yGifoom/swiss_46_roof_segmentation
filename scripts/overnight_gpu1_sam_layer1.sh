#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=1
source /rcp-scratch/students/giovanni_matteo_emma/.santanto/setup/use_shared_environment.sh
cd /rcp-scratch/students/giovanni_matteo_emma/.santanto/swiss_46_roof_segmentation

SAM_DIR=/rcp-scratch/students/giovanni_matteo_emma/.santanto/sam_snapped_train_labels
RUN_DIR=/rcp-scratch/students/giovanni_matteo_emma/.santanto/runs/m2f_ms_perim_layer1_sam
mkdir -p "$SAM_DIR" "$RUN_DIR"

echo "[ven 11 dic 2026, 01:17:37, CET] === PHASE 1: Guarded SAM ViT-B snapping on 13,334 train tiles (GPU 1) ==="
python scripts/sam_snap_train_labels.py \
    --output-dir "$SAM_DIR" \
    --box-pad-px 12 \
    --min-iou 0.68 \
    --max-area-delta 0.20 \
    --min-grad-gain 1.15

echo "[ven 11 dic 2026, 01:17:37, CET] === PHASE 2: START RUN 2 (Layer 1 + SAM-snapped train, merged) on GPU 1 ==="
python train_m2f.py \
    --output "$RUN_DIR" \
    --label-dir-override "$SAM_DIR" \
    --img-size 512 \
    --batch-size 8 \
    --grad-accum 2 \
    --workers 8 \
    --epochs 16 \
    --time-budget-min 420 \
    --lr 1e-4 \
    --degrade-mode mixed \
    --clean-prob 0.15 \
    --instance-mode merged \
    --seed 42

echo "[ven 11 dic 2026, 01:17:37, CET] === EVAL RUN 2 on test (1946rand, 1000 samples) ==="
python eval_m2f.py \
    --checkpoint "$RUN_DIR/best.pt" \
    --split test \
    --degrade-mode 1946rand \
    --max-samples 1000 \
    --scales 1.0 1.5 \
    --scale-weights 0.55 0.45 \
    --overlap 0.5 \
    --seed 42 \
    --output-json "$RUN_DIR/eval_test_1946rand.json"

echo "[ven 11 dic 2026, 01:17:37, CET] === EVAL RUN 2 on test (clean, 1000 samples) ==="
python eval_m2f.py \
    --checkpoint "$RUN_DIR/best.pt" \
    --split test \
    --degrade-mode clean \
    --max-samples 1000 \
    --scales 1.0 1.5 \
    --scale-weights 0.55 0.45 \
    --overlap 0.5 \
    --seed 42 \
    --output-json "$RUN_DIR/eval_test_clean.json"

echo "[ven 11 dic 2026, 01:17:37, CET] === RUN 2 COMPLETE ==="
