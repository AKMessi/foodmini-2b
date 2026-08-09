# FoodMini mobile salvage — Phase 0 environment audit

Audit epoch: `1786250475` (`2026-08-09T04:41:15Z`).

## Outcome

Phase 0 passed. The repository is readable and the authenticated operator has remote GitHub admin
access. The private source Hugging Face repository is readable. The previously absent final Hugging
Face repository was created empty and verified private. No model or dataset file was downloaded or
uploaded.

Repository policy requires an operator review at the end of every phase. It also states that Phase
2B is CPU-only and forbids model-weight downloads or paid GPU work without a new approval. Work is
therefore paused after committing and pushing this audit.

## Paid-runtime budget

- `GPU_HOURLY_USD=0.27`
- `MAX_COMPUTE_USD=3.10`
- `I_UNDERSTAND_THIS_IS_PAID=1`
- absolute allowed runtime: `floor(3.10 / 0.27 * 3600) = 41333` seconds
- repository-wide protected reserve: USD 1.50
- threshold policy: optional work stops at 80%; preservation-only at 90%; expensive work is
  interrupted at 95%

The reusable guard is `scripts/salvage_budget.py`; the polling wrapper is
`scripts/salvage_budget_watchdog.sh`. The live state and append-only audit are written to
`artifacts/salvage/cost_live.json` and `reports/salvage/COST_LOG.md`.

## Repository and remotes

- working directory: `/workspace/foodmini-salvage`
- branch: `salvage/mobile-llamacpp-v0.1`
- starting commit: `df6fba5`
- worktree at audit start: clean
- GitHub repository: `AKMessi/foodmini-2b`, private, viewer permission `ADMIN`
- Git push dry-run: passed for `salvage/mobile-llamacpp-v0.1`
- source HF repository: `AKMESSI/FoodMini-2B-GGUF`, private and readable
- source HF revision observed: `498ad0719dda91a1874b456a4368c84e10a6330d`
- final HF repository: `AKMESSI/FoodMini-2B-Mobile-GGUF`, created private
- final HF initial revision: `60363c7302acb241f369748a931926755300ff8b`

## Runtime

- GPU: NVIDIA RTX A5000, 24564 MiB, idle, 1 MiB reported in use
- NVIDIA driver: `580.159.04`
- driver CUDA capability: `13.0`
- CUDA compiler: `12.4`, build `V12.4.131`
- Python: `3.11.10`
- pip: `24.2`
- Hugging Face identity: `AKMESSI`
- GitHub identity: `AKMessi`
- host RAM: 503 GiB total, 407 GiB available at audit
- swap: none
- `/workspace`: 965 TiB reported size, 228 TiB available

`df` identifies `/workspace` as `mfs#ca-mtl-1.runpod.net:9421`, which conflicts with the task's
statement that the volume is local. The conservative engineering assumption is that `/workspace`
remains the only durable task path, while all critical results must still be pushed/uploaded before
handoff.

## Environment variables recorded without secrets

- `SOURCE_HF_REPO=AKMESSI/FoodMini-2B-GGUF`
- `FINAL_HF_REPO=AKMESSI/FoodMini-2B-Mobile-GGUF`
- `GITHUB_REPO=AKMessi/foodmini-2b`
- `HF_HOME=/workspace/hf-cache`
- `WORKSPACE=/workspace/foodmini-salvage`

No credential value was printed or committed.

## Phase gate

Next authorized phase is Phase 1 (fast CPU test baseline) only after operator review. Phase 2 model
downloads remain separately prohibited by `AGENTS.md` until a new operator approval explicitly
authorizes them.
