# Exact RunPod execution plan

Status: copy-paste plan only. Execute only after a separate explicit operator decision to incur GPU
cost. The initial GPU action is student-only; **Food-R1 must not be downloaded**.

## A. Put the repository on the Pod

Choose one method. Replace placeholders; never paste a real token into a committed file.

```bash
cd /workspace
git clone "https://github.com/OWNER/foodmini-2b.git"
```

Or, from the local machine:

```bash
scp -r "/local/path/foodmini-2b" "root@POD_SSH_HOST:/workspace/foodmini-2b"
```

## B. Enter the repository

```bash
cd /workspace/foodmini-2b
```

## C. Set the required environment

Use the actual price shown by RunPod and the actual UTC Pod creation time. Do not use the shell-login
time. The public student may not need a token; if one is needed, scope it read-only.

```bash
export HF_TOKEN="..."
export HF_HOME="/workspace/.cache/huggingface"
export GPU_HOURLY_USD="..."
export MAX_COMPUTE_USD="6.50"
export PROTECTED_RESERVE_USD="1.50"
export POD_START_TIMESTAMP="..."
```

## D. Install and verify the isolated environment

This is the exact first command after entering the repository and setting the environment:

```bash
bash scripts/setup_runpod.sh
```

## E. Review cost and CPU/data preflight

```bash
source /workspace/foodmini-venv/bin/activate
export PYTHONPATH="$PWD/src"
python scripts/budget_guard.py --projected-hours 1.0
I_UNDERSTAND_THIS_IS_PAID=1 python scripts/phase2_preflight.py \
  --config configs/smoke_qlora.yaml \
  --require-training-dataset \
  --require-paid-environment
```

The second command validates all 20 partial-supervision records, their exact 3/9/8 task counts, the
manifest inheritance contract, the budget environment, and explicit paid confirmation. It performs no
model download. Stop if it reports any error.

## F. Launch only after operator review

```bash
export I_UNDERSTAND_THIS_IS_PAID=1
bash scripts/start_paid_smoke.sh
```

The launcher rechecks the budget and data gate before download. It downloads only
`Qwen/Qwen3.5-2B` at revision `15852e8c16360a2fea060d615a32b45270f8a8fc`. Do not pass
`--include-teacher`; Food-R1 is excluded from the initial smoke.

## G. Inspect results

```bash
bash scripts/list_smoke_artifacts.sh
jq . /workspace/foodmini-2b/artifacts/smoke_qwen35_2b/smoke_result.json
jq .aggregate /workspace/foodmini-2b/artifacts/smoke_qwen35_2b/controlled_evaluation.json
nvidia-smi
```

## H. Archive small critical artifacts

```bash
bash scripts/backup_checkpoints.sh
ls -lh /workspace/foodmini-backups/
```

Do not add `--include-base-cache` for the normal smoke backup.

## I. Download and verify the archive

Run from the local machine, substituting the emitted archive name:

```bash
scp "root@POD_SSH_HOST:/workspace/foodmini-backups/foodmini-smoke-TIMESTAMP.tar.gz" .
scp "root@POD_SSH_HOST:/workspace/foodmini-backups/foodmini-smoke-TIMESTAMP.tar.gz.sha256" .
sha256sum -c foodmini-smoke-TIMESTAMP.tar.gz.sha256
```

## J. Stop billing manually

After following `reports/RUNPOD_CLEANUP_CHECKLIST.md`, exit SSH and manually terminate the Pod in the
RunPod dashboard. Delete unneeded persistent volumes manually and refresh the billing page to confirm
that billing stopped.
