#!/usr/bin/env bash
set -euo pipefail

# 2-GPU DDP Run 3 on GPUs 0 and 2 (GPU 3 strictly off-limits!)
export CUDA_VISIBLE_DEVICES=0,2
source /rcp-scratch/students/giovanni_matteo_emma/.santanto/setup/use_shared_environment.sh
cd /rcp-scratch/students/giovanni_matteo_emma/.santanto/swiss_46_roof_segmentation

CLEAN_LABELS=/rcp-scratch/students/giovanni_matteo_emma/.santanto/cleaned_train_labels_v2_rigid_sam_ndsm/labels
RUN_DIR=/rcp-scratch/students/giovanni_matteo_emma/.santanto/runs/m2f_ms_perim_v3_clean_ddp
mkdir -p "$RUN_DIR"

echo "[$(date)] === START RUN 3 (2-GPU DDP on GPUs 0,2 | Cleaned v2 Rigid-SAM + Run1 + nDSM + ignore_masks | 20 ep) ==="
torchrun --standalone --nproc_per_node=2 train_m2f.py \
    --output "$RUN_DIR" \
    --label-dir-override "$CLEAN_LABELS" \
    --img-size 512 \
    --batch-size 8 \
    --grad-accum 1 \
    --workers 6 \
    --epochs 20 \
    --time-budget-min 420 \
    --lr 1e-4 \
    --degrade-mode mixed \
    --clean-prob 0.15 \
    --instance-mode merged \
    --seed 42

echo "[$(date)] === EVAL RUN 3 on test (1946rand, 1000 samples, GPU 2) ==="
CUDA_VISIBLE_DEVICES=2 python eval_m2f.py \
    --checkpoint "$RUN_DIR/best.pt" \
    --split test \
    --degrade-mode 1946rand \
    --max-samples 1000 \
    --scales 1.0 1.5 \
    --scale-weights 0.55 0.45 \
    --overlap 0.5 \
    --seed 42 \
    --output-json "$RUN_DIR/eval_test_1946rand.json"

echo "[$(date)] === EVAL RUN 3 on test (clean, 1000 samples, GPU 2) ==="
CUDA_VISIBLE_DEVICES=2 python eval_m2f.py \
    --checkpoint "$RUN_DIR/best.pt" \
    --split test \
    --degrade-mode clean \
    --max-samples 1000 \
    --scales 1.0 1.5 \
    --scale-weights 0.55 0.45 \
    --overlap 0.5 \
    --seed 42 \
    --output-json "$RUN_DIR/eval_test_clean.json"

echo "[$(date)] === RUN 3 COMPLETE ==="
