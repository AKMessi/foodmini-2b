#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="${PYTHONPATH:-}:$ROOT_DIR/src"

for name in GPU_HOURLY_USD MAX_COMPUTE_USD PROTECTED_RESERVE_USD POD_START_TIMESTAMP; do
  if [[ -z "${!name:-}" ]]; then
    echo "ERROR: required environment variable $name is not set." >&2
    exit 2
  fi
done

echo "=== PAID SMOKE COST GATE ==="
echo "GPU hourly price: USD $GPU_HOURLY_USD/hour"
python scripts/budget_guard.py \
  --projected-hours 1.0 \
  --log artifacts/smoke_qwen35_2b/prelaunch_cost_log.jsonl \
  --stop-request artifacts/smoke_qwen35_2b/GRACEFUL_STOP_REQUESTED.json
echo "Estimated smoke ceiling: USD 0.69"
echo "Student download payload: 4,571,274,023 bytes (4.257 GiB)"
echo "Expected free disk: at least 30 GiB; 40 GiB recommended"
echo "Expected artifacts: /workspace/foodmini-2b/artifacts/smoke_qwen35_2b"
echo "Expected backup archives: /workspace/foodmini-backups"

if [[ "${I_UNDERSTAND_THIS_IS_PAID:-}" != "1" ]]; then
  echo "REFUSED: set I_UNDERSTAND_THIS_IS_PAID=1 after reviewing the projection." >&2
  echo "No model download or training was started."
  exit 2
fi

# This CPU gate intentionally occurs before the model download inside run_smoke.sh.
python scripts/phase2_preflight.py \
  --config configs/smoke_qlora.yaml \
  --require-training-dataset \
  --require-paid-environment \
  --report artifacts/smoke_qwen35_2b/prelaunch_preflight.json

echo "Starting the bounded student-only smoke. Food-R1 will not be downloaded."
bash scripts/run_smoke.sh
