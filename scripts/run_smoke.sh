#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="${PYTHONPATH:-}:$ROOT_DIR/src"
OUTPUT_DIR="${SMOKE_OUTPUT_DIR:-/workspace/foodmini-2b/artifacts/smoke_qwen35_2b}"
mkdir -p "$OUTPUT_DIR"

echo "[1/21] Environment audit"
bash scripts/setup_runpod.sh --verify-only | tee "$OUTPUT_DIR/environment_audit.log"

echo "[2/21] Budget projection"
python scripts/budget_guard.py \
  --projected-hours 1.0 \
  --log "$OUTPUT_DIR/cost_log.jsonl" \
  --stop-request "$OUTPUT_DIR/GRACEFUL_STOP_REQUESTED.json"

echo "[3/21] Canonical manifest validation and paid-data gate"
python scripts/phase2_preflight.py \
  --config configs/smoke_qlora.yaml \
  --require-training-dataset \
  --require-paid-environment \
  --report "$OUTPUT_DIR/preflight.json"
python scripts/validate_manifest.py data/manifests/smoke_20.jsonl \
  --report "$OUTPUT_DIR/manifest_validation.json"
python scripts/validate_supervision.py data/training/smoke_20.jsonl \
  --manifest data/manifests/smoke_20.jsonl \
  --report "$OUTPUT_DIR/supervision_validation.json"

echo "[4/21] Exact/perceptual duplicate and leakage checks"
python scripts/audit_datasets.py data/manifests/smoke_20.jsonl \
  --report "$OUTPUT_DIR/dataset_audit.json"
python scripts/detect_duplicates.py data/manifests/smoke_20.jsonl \
  --report "$OUTPUT_DIR/duplicate_report.json"

echo "[5/21] Pinned student-only model download"
python scripts/download_smoke_models.py \
  --record "$OUTPUT_DIR/model_download_manifest.json"

echo "[6-17/21] Model/processor load, module inspection, LoRA discovery, forward, backward,"
echo "             bounded training, checkpoint save/stop/resume, adapter save/reload, generation"
bash scripts/gpu_watchdog.sh > "$OUTPUT_DIR/gpu_watchdog.log" 2>&1 &
watchdog_pid=$!
cleanup() {
  kill "$watchdog_pid" 2>/dev/null || true
  echo "Stopping Python or exiting SSH does not stop RunPod billing."
  echo "*** TERMINATE THE RUNPOD POD MANUALLY NOW ***"
}
trap cleanup EXIT

python scripts/train.py \
  --config configs/smoke_qlora.yaml \
  --dataset data/training/smoke_20.jsonl \
  --output-dir "$OUTPUT_DIR" \
  --execute-smoke

echo "[18/21] Prediction schema validation"
python scripts/evaluate_smoke.py \
  --predictions "$OUTPUT_DIR/predictions.json" \
  --manifest data/manifests/smoke_20.jsonl \
  --checks data/manifests/smoke_controlled_checks.jsonl \
  --output "$OUTPUT_DIR/controlled_evaluation.json"

echo "[19/21] Controlled non-food evaluation passed"
echo "[20/21] Aggregate smoke metrics written"
test -s "$OUTPUT_DIR/smoke_result.json"
test -s "$OUTPUT_DIR/controlled_evaluation.json"

echo "[21/21] VRAM, host memory, elapsed time, and estimated cost report"
python scripts/budget_guard.py \
  --projected-hours 0 \
  --log "$OUTPUT_DIR/cost_log.jsonl" \
  --stop-request "$OUTPUT_DIR/GRACEFUL_STOP_REQUESTED.json"
python scripts/list_smoke_artifacts.sh "$OUTPUT_DIR"
echo "SMOKE PIPELINE FINISHED. No production training was started or scheduled."
