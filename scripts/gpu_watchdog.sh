#!/usr/bin/env bash
set -u

# This watchdog never deletes a Pod. It only asks the training process to checkpoint.
while true; do
  python scripts/budget_guard.py \
    --log artifacts/cost_log.jsonl \
    --stop-request artifacts/GRACEFUL_STOP_REQUESTED.json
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
  sleep 30
done
