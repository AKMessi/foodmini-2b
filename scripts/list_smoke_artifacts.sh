#!/usr/bin/env bash
set -euo pipefail

OUTPUT_DIR="${1:-/workspace/foodmini-2b/artifacts/smoke_qwen35_2b}"
echo "Critical artifacts to copy before terminating the Pod:"
for path in \
  "$OUTPUT_DIR/adapter" \
  "$OUTPUT_DIR/checkpoints" \
  "$OUTPUT_DIR/smoke_result.json" \
  "$OUTPUT_DIR/controlled_evaluation.json" \
  "$OUTPUT_DIR/predictions.json" \
  "$OUTPUT_DIR/provenance.json" \
  "$OUTPUT_DIR/lora_targets.json" \
  "$OUTPUT_DIR/model_download_manifest.json" \
  "$OUTPUT_DIR/cost_log.jsonl" \
  "$OUTPUT_DIR/gpu_watchdog.log"; do
  if [[ -e "$path" ]]; then
    du -sh "$path"
  else
    echo "MISSING: $path"
  fi
done
echo "Also copy the timestamped archive and its .sha256 sidecar from /workspace/foodmini-backups."
echo "Exiting SSH does not stop billing; manually terminate the Pod in the RunPod dashboard."
