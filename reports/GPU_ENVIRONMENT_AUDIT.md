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
