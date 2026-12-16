#!/usr/bin/env bash
set -euo pipefail

GPU_ID="${1:-2}"
RUN_NAME="${2:-m2f_ms_perim_v1}"
shift 2 || true

if [[ "$GPU_ID" == *"3"* ]]; then
    echo "ERROR: GPU 3 is strictly off limits!" >&2
    exit 1
fi

source /rcp-scratch/students/giovanni_matteo_emma/.santanto/setup/use_shared_environment.sh
cd /rcp-scratch/students/giovanni_matteo_emma/.santanto/swiss_46_roof_segmentation

OUT_DIR="/rcp-scratch/students/giovanni_matteo_emma/.santanto/runs/${RUN_NAME}"
mkdir -p "$OUT_DIR"

export CUDA_VISIBLE_DEVICES="$GPU_ID"
echo "Launching Mask2Former training on GPU $GPU_ID -> $OUT_DIR"
exec python train_m2f.py \
    --output "$OUT_DIR" \
    --img-size 512 \
    --batch-size 8 \
    --grad-accum 2 \
    --workers 8 \
    --epochs 16 \
    --time-budget-min 360 \
    --lr 1e-4 \
    --degrade-mode mixed \
    --clean-prob 0.15 \
    --instance-mode merged \
    "$@"
