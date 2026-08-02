#!/usr/bin/env bash
set -euo pipefail

: "${POD_START_TIMESTAMP:?set to the actual UTC Pod creation timestamp}"
export GPU_HOURLY_USD="${GPU_HOURLY_USD:-0.69}"
export MAX_COMPUTE_USD="${MAX_COMPUTE_USD:-6.50}"
export PROTECTED_RESERVE_USD="${PROTECTED_RESERVE_USD:-1.50}"

mkdir -p artifacts/smoke_qwen35_2b
python scripts/budget_guard.py --projected-hours 1.0

bash scripts/gpu_watchdog.sh > artifacts/smoke_qwen35_2b/gpu_watchdog.log 2>&1 &
watchdog_pid=$!
cleanup() {
  kill "$watchdog_pid" 2>/dev/null || true
  echo "Stopping Python does not stop RunPod billing."
  echo "*** TERMINATE THE RUNPOD POD MANUALLY NOW ***"
}
trap cleanup EXIT

python scripts/train.py \
  --config configs/smoke_qlora.yaml \
  --dataset data/training/smoke_20.jsonl \
  --output-dir artifacts/smoke_qwen35_2b \
  --execute-smoke
