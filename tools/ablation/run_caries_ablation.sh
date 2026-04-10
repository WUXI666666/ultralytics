#!/usr/bin/env bash
set -euo pipefail

# Example:
# bash tools/ablation/run_caries_ablation.sh data/caries.yaml 0 /path/to/instances_val.json

DATA_YAML=${1:-data/caries.yaml}
DEVICE=${2:-0}
ANN_JSON=${3:-}

python tools/ablation/run_caries_ablation.py \
  --data "${DATA_YAML}" \
  --device "${DEVICE}" \
  --annotation-json "${ANN_JSON}" \
  --project runs/caries_ablation \
  --imgsz 640 \
  --epochs 100 \
  --batch 16 \
  --workers 8 \
  --split val
