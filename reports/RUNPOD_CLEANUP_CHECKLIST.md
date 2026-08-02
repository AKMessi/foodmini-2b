# RunPod cleanup checklist

Do not interpret a stopped Python process, closed terminal, or exited SSH session as stopped billing.

- Confirm `scripts/run_smoke.sh` and the GPU watchdog have stopped.
- Run `bash scripts/list_smoke_artifacts.sh` and inspect every missing item.
- Run `bash scripts/backup_checkpoints.sh` to archive adapters, configs, reports, metrics, logs, and trainer state.
- Download the archive and its `.sha256` sidecar to the local machine.
- Verify the downloaded archive with `sha256sum -c <archive>.sha256` (or `Get-FileHash` on Windows).
- Inspect remaining processes with `nvidia-smi`, `ps aux`, and `pgrep -af 'python|train|smoke'`.
- Inspect disk usage with `df -h /workspace` and `du -sh /workspace/*`.
- Confirm the full base-model cache was not accidentally included in the default backup.
- Exit SSH.
- Manually terminate the RunPod Pod in the RunPod dashboard.
- Manually delete any unneeded persistent/network volumes after verifying the local archive.
- Refresh the RunPod dashboard and confirm billing has stopped.

The repository intentionally has no automatic Pod-deletion or upload command.
