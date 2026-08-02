#!/usr/bin/env bash
set -euo pipefail

SOURCE_DIR="${1:-/workspace/foodmini-2b}"
BACKUP_DIR="${2:-/workspace/foodmini-backups}"
INCLUDE_BASE_CACHE=0
if [[ "${3:-}" == "--include-base-cache" ]]; then
  INCLUDE_BASE_CACHE=1
fi

SOURCE_DIR="$(cd "$SOURCE_DIR" && pwd)"
mkdir -p "$BACKUP_DIR"
STAGING_DIR="$BACKUP_DIR/.foodmini-smoke-staging"
mkdir -p "$STAGING_DIR"

echo "Resumable staging directory: $STAGING_DIR"
rsync_args=(
  -a --partial --prune-empty-dirs
  --include='/configs/***'
  --include='/reports/***'
  --include='/artifacts/**/adapter/***'
  --include='/artifacts/**/emergency_adapter/***'
  --include='/artifacts/**/checkpoint*/adapter_*.safetensors'
  --include='/artifacts/**/*metrics*.json'
  --include='/artifacts/**/*result*.json'
  --include='/artifacts/**/*evaluation*.json'
  --include='/artifacts/**/*provenance*.json'
  --include='/artifacts/**/*trainer_state*.json'
  --include='/artifacts/**/*.log'
  --include='/artifacts/**/*.jsonl'
  --include='/artifacts/**/*.yaml'
  --include='/artifacts/**/*.json'
  --exclude='/.git/***'
  --exclude='/**/.cache/***'
  --exclude='/**/models--*/***'
  --exclude='/**/model.safetensors'
  --exclude='*'
)
rsync "${rsync_args[@]}" "$SOURCE_DIR/" "$STAGING_DIR/"

if (( INCLUDE_BASE_CACHE == 1 )); then
  echo "Explicit base-cache inclusion requested; copying cache may create a multi-gigabyte archive."
  rsync -a --partial "$SOURCE_DIR/.cache/" "$STAGING_DIR/.cache/"
else
  echo "Full base-model caches are excluded by default."
fi

(
  cd "$STAGING_DIR"
  find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
)
timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
archive="$BACKUP_DIR/foodmini-smoke-${timestamp}.tar.gz"
tar -C "$STAGING_DIR" -czf "$archive" .
sha256sum "$archive" > "$archive.sha256"
du -h "$archive" "$archive.sha256"
echo "Archive created locally only: $archive"
echo "Nothing was uploaded. Verify the archive checksum after downloading it."
