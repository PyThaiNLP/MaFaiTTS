#!/usr/bin/env bash
set -euo pipefail

NUM_GPUS="${1:-2}"
EPOCHS="${2:-4}"
BATCH="${3:-1}"
ACCUM="${4:-8}"
LR="${5:-1.5e-4}"

mkdir -p logs checkpoints
STAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="logs/train_${STAMP}.log"
ln -sf "$LOG_FILE" "logs/latest.log"

accelerate launch \
  --num_processes "$NUM_GPUS" \
  --mixed_precision bf16 \
  scripts/07_train_lora.py \
  --train-jsonl data/train.jsonl \
  --val-jsonl data/val.jsonl \
  --output-dir checkpoints \
  --num-epochs "$EPOCHS" \
  --batch-size "$BATCH" \
  --grad-accum "$ACCUM" \
  --lr "$LR" \
  --log-every 200 2>&1 | tee -a "$LOG_FILE"
