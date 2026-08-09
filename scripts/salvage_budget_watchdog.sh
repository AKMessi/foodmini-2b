#!/usr/bin/env bash
set -u

start_epoch="${SALVAGE_START_EPOCH:?Set SALVAGE_START_EPOCH to the recorded audit epoch}"
interval_seconds="${SALVAGE_WATCHDOG_INTERVAL_SECONDS:-60}"

while true; do
  python scripts/salvage_budget.py \
    --start-epoch "$start_epoch" \
    --stage watchdog \
    --stage-kind preservation
  status=$?
  if [ "$status" -ne 0 ]; then
    echo "Budget watchdog stopped with status $status; preserve artifacts and do not start paid work."
    exit "$status"
  fi
  sleep "$interval_seconds"
done
