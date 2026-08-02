#!/usr/bin/env bash
set -u

# This watchdog never deletes a Pod. It only asks the training process to checkpoint.
cost_log="${WATCHDOG_COST_LOG:-artifacts/cost_log.jsonl}"
stop_request="${WATCHDOG_STOP_REQUEST:-artifacts/GRACEFUL_STOP_REQUESTED.json}"
# Reserve one hour at the current USD 0.70/hour rate for evaluation and preservation.
checkpoint_buffer_usd="${WATCHDOG_CHECKPOINT_BUFFER_USD:-0.70}"
warning_percentages="${WATCHDOG_WARNING_PERCENTAGES:-70,80,90}"
interval_seconds="${WATCHDOG_INTERVAL_SECONDS:-30}"

while true; do
  python scripts/budget_guard.py \
    --log "$cost_log" \
    --stop-request "$stop_request" \
    --checkpoint-buffer-usd "$checkpoint_buffer_usd" \
    --warning-percentages "$warning_percentages"
  status=$?
  if [ "$status" -eq 3 ]; then
    echo "Stopping Python does not stop RunPod billing."
    echo "*** TERMINATE THE RUNPOD POD MANUALLY NOW ***"
    exit 3
  fi
  if [ "$status" -ne 0 ]; then
    echo "Budget guard configuration failed; do not start or continue paid work."
    exit "$status"
  fi
  sleep "$interval_seconds"
done
