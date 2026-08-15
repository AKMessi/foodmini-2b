# FoodMini v0.2 CPU Baseline

Measured on 2026-08-15 IST before v0.2 implementation, using the existing local Python 3.14
environment.

| Check | Baseline result |
|---|---|
| `python -m pytest` | Collection failed: `scripts/validate_gguf.py` imported POSIX-only `resource` on Windows |
| pytest excluding that module | 86 passed |
| schema/manifest/provenance/evaluation/nutrition/audit/salvage subset | 31 passed |
| `python -m ruff check .` | passed |
| `python -m ruff format --check .` | 22 pre-existing files would be reformatted; 66 already formatted |
| `python -m mypy src scripts` | 15 pre-existing errors in seven legacy GPU/HF scripts |

The collection failure is a real cross-platform CPU-test defect and is fixed in the first v0.2
change. The formatting baseline is recorded rather than rewriting unrelated legacy files. Mypy
failures concern legacy `resource` typing, Transformers `generate` typing, a callback parameter
name, and a nullable Hugging Face sibling list; v0.2 changed files will be type-checked separately
and the full result will remain visible in the final report.

No model weights were loaded, no dataset was downloaded, no GPU was used, and no cost was incurred.

## Final CPU verification after implementation

Measured on 2026-08-15 IST:

| Check | Final result |
|---|---|
| `python -m pytest` | 117 passed in 4.91 s |
| `python -m ruff check .` | passed |
| changed-file `ruff format --check` | 34 files already formatted |
| `python -m mypy src scripts` | success across 98 source files |
| `python -m compileall -q src scripts tests` | passed |
| dataset-audit parser | 7 records valid: 2 attribution-approved, 2 manual review, 3 research-only |
| v0.2 validation schema | 52 records, zero errors |
| sealed production schema | 0 records, zero errors |
| train/validation/production leakage audit | passed; counts 1,708 / 52 / 0 |
| v0.2 training CPU dry-run | 1,708 loaded; serialization, loss masks, aggregation, and ranking passed |
| exact image-materialization dry-run | 1,760 images planned; 30 GB reserve and 18.45 GB conservative payload ceiling enforced |

The initial Windows test-collection defect and 11 legacy mypy defects in GPU/HF scripts were fixed
with cross-platform memory helpers, explicit Transformers typing boundaries, nullable HF metadata
handling, and the correct Trainer callback signature. No legacy formatting sweep was performed.

No Qwen weights were loaded, no model inference or training ran, no data/model payload was downloaded,
no GPU/CUDA/RunPod action occurred, and measured mission compute spend is USD 0.00.
