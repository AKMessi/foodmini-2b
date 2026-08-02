# GPU environment audit

Date: 2026-08-02 UTC

Status: setup passed after a recorded compatibility repair.

- GPU: NVIDIA GeForce RTX 4090, 24,564 MiB VRAM.
- Driver: 550.127.05; host CUDA capability/toolkit: 12.4 / 12.4.131.
- Host RAM: 251 GiB total, 203 GiB initially available; no swap.
- Disk: 352 TiB initially available on `/workspace`; 40 GiB initially available on `/`.
- Python: CPython 3.11.10 in `/workspace/foodmini-venv`.
- Runtime: PyTorch 2.6.0+cu124, torchvision 0.21.0+cu124, Transformers 5.14.1,
  PEFT 0.20.0, TRL 1.9.2, bitsandbytes 0.50.0.
- `torch.cuda.is_available()` passed and bitsandbytes reported a CUDA-enabled native library.
- Required paid variables were present: rate USD 0.69/hour, compute ceiling USD 6.50,
  reserve USD 1.50, Pod start 2026-08-02T04:36:05Z, HF cache `/workspace/hf-cache`, and paid
  confirmation `1`.
- Initial Git commit: `cce42ff97097e6ce5f967024f436f2a8e4bb2b50`; worktree was clean.
- Production-schema SHA-256: `c8983b007e77adc91064a11f007bdc1f8c332bc453cfb84ede2f94e545ba6e97`.

The original lock installed PyTorch 2.13.0+cu130, which driver 550 could not initialize. The complete
failure is in `artifacts/smoke_qwen35_2b/setup_runpod.log`. The lock was repaired to the compatible
PyTorch 2.6.0+cu124 / torchvision 0.21.0+cu124 / Triton 3.2.0 / SymPy 1.13.1 set. Setup then passed;
see `setup_runpod_retry2.log`.

## Restarted Pod audit (2026-08-02 UTC)

The preserved network volume was attached to a new container whose PID 1 start time and
`POD_START_TIMESTAMP` both resolve to `2026-08-02T05:51:44Z`. The configured restarted-Pod rate is
USD 0.70/hour. At the initial recorded budget snapshot (`2026-08-02T06:10:00Z`), restarted-Pod
lifetime was 0.304627 hours and estimated restarted-Pod spend was USD 0.213239. This is container
lifetime billing, not a claim of GPU utilization; the GPU was idle during the audit.

- GPU remains an RTX 4090 with 24,564 MiB VRAM and driver 550.127.05; `nvidia-smi` reports CUDA 12.4.
- CUDA toolkit remains 12.4.131.
- RAM is 251 GiB total with approximately 201 GiB available at audit time; no swap.
- The existing `/workspace/foodmini-venv` is intact with Python 3.11.10, PyTorch 2.6.0+cu124,
  torchvision 0.21.0+cu124, Transformers 5.14.1, PEFT 0.20.0, TRL 1.9.2, bitsandbytes 0.50.0,
  Accelerate 1.14.0, Datasets 5.0.1, Safetensors 0.8.0, and huggingface-hub 1.26.0.
- The pinned Qwen3.5-2B snapshot and its 4,548,221,488-byte weight shard are present under
  `/workspace/hf-cache`; no Food-R1 checkpoint or GGUF was found.
- No model-training, teacher-generation, or other GPU process was active.
- `HF_TOKEN` and `FINAL_HF_REPO` were absent. No upload was attempted.

The production schema remains byte-identical with SHA-256
`c8983b007e77adc91064a11f007bdc1f8c332bc453cfb84ede2f94e545ba6e97`.
