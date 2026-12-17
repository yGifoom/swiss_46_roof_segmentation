#!/usr/bin/env bash
set -euo pipefail

# 2-GPU DDP training and evaluation for the final model (Run 3).
# Override paths via environment variables if needed.
MANIFEST="${MANIFEST:-data/swissimage_20000/manifest.jsonl}"
CLEAN_LABELS="${CLEAN_LABELS:-data/cleaned_train_labels_v2/labels}"
RUN_DIR="${RUN_DIR:-runs/m2f_run3}"
NPROC="${NPROC:-2}"

mkdir -p "$RUN_DIR"

echo "[$(date)] === START RUN 3 (${NPROC}-GPU DDP | Cleaned v2 Rigid-SAM + Run1 + nDSM + ignore_masks | 20 ep) ==="
torchrun --standalone --nproc_per_node="$NPROC" train_m2f.py \
    --manifest "$MANIFEST" \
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

echo "[$(date)] === EVAL RUN 3 on test (1946rand, 1000 samples) ==="
python eval_m2f.py \
    --manifest "$MANIFEST" \
    --checkpoint "$RUN_DIR/best.pt" \
    --split test \
    --degrade-mode 1946rand \
    --max-samples 1000 \
    --scales 1.0 1.5 \
    --scale-weights 0.55 0.45 \
    --overlap 0.5 \
    --seed 42 \
    --output-json "$RUN_DIR/eval_test_1946rand.json"

echo "[$(date)] === EVAL RUN 3 on test (clean, 1000 samples) ==="
python eval_m2f.py \
    --manifest "$MANIFEST" \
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
